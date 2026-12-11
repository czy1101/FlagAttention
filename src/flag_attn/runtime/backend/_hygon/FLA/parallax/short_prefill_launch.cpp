// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <strings.h>
#include <unistd.h>
#include <utility>
#include <structmember.h>

#include <c10/macros/Macros.h>
#if !__has_include(<gflags/gflags.h>)
#undef C10_USE_GFLAGS
#endif
#if !__has_include(<glog/logging.h>)
#undef C10_USE_GLOG
#endif
#include <ATen/EmptyTensor.h>
#include <ATen/core/Tensor.h>
#include <ATen/core/grad_mode.h>
#include <ATen/PythonTorchFunctionTLS.h>
#include <c10/core/impl/TorchDispatchModeTLS.h>
#include <c10/hip/HIPCachingAllocator.h>
#include <c10/hip/HIPStream.h>
#include <hip/hip_runtime_api.h>
#include <torch/csrc/autograd/python_variable.h>
#include <pybind11/pybind11.h>

namespace py = pybind11;

namespace {
constexpr double kScale64 = 0.125;
constexpr double kScale100 = 0.1;
constexpr double kScale128 = 0x1.6a09e667f3bcdp-4;

struct Kernel {
  hipFunction_t function = nullptr;
  unsigned blocks_x = 0;
  unsigned blocks_y = 0;
  unsigned threads = 0;
  unsigned shared = 0;
  bool compact = false;
  py::object compiled;
  py::object pre_run_hooks;
};

int kernel_index(int64_t batch, int64_t length, int64_t heads, int64_t dim) {
  if (batch == 1 && dim == 64) {
    if (length == 15 && heads == 2) return 0;
    if (length == 63 && heads == 1) return 1;
    if (length == 111 && heads == 2) return 2;
  }
  if (batch == 2) {
    if (length == 512 && heads == 8 && dim == 64) return 3;
    if (length == 1024 && heads == 2 && dim == 64) return 4;
    if (length == 2048 && heads == 8 && dim == 128) return 5;
    if (length == 8192 && heads == 16 && dim == 128) return 8;
  }
  if (batch == 3 && length == 1024 && heads == 8 && dim == 128) return 6;
  if (batch == 3 && length == 111 && heads == 2 && dim == 100) return 7;
  return -1;
}

py::object intern(const char* value) {
  PyObject* object = PyUnicode_InternFromString(value);
  if (!object) throw py::error_already_set();
  return py::reinterpret_steal<py::object>(object);
}

struct PrefillNames {
  py::object scale = intern("scale");
  py::object window_size = intern("window_size");
  py::object cu_seqlens = intern("cu_seqlens");
  py::object stage = intern("stage");
  py::object prefill = intern("prefill");
  py::object vendor_name = intern("vendor_name");
  py::object hygon = intern("hygon");
  py::object launch_enter_hook = intern("launch_enter_hook");
  py::object launch_exit_hook = intern("launch_exit_hook");
  py::object calls = intern("calls");
};

bool same_name(PyObject* key, const py::object& name) {
  return key == name.ptr() || PyUnicode_Compare(key, name.ptr()) == 0;
}

bool has_default_options(PyObject* const* values, PyObject* names, double scale,
                         const PrefillNames& keys) {
  if (names == nullptr) return true;
  for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(names); ++i) {
    auto* key = PyTuple_GET_ITEM(names, i);
    auto* value = values[i];
    if (same_name(key, keys.scale)) {
      if (value != Py_None && (!PyFloat_CheckExact(value) || PyFloat_AS_DOUBLE(value) != scale)) return false;
    } else if (same_name(key, keys.window_size)) {
      int overflow = 0;
      if (value != Py_None &&
          (!PyLong_CheckExact(value) || PyLong_AsLongAndOverflow(value, &overflow) != -1 || overflow)) return false;
    } else if (same_name(key, keys.cu_seqlens)) {
      if (value != Py_None) return false;
    } else if (same_name(key, keys.stage)) {
      if (!PyUnicode_CheckExact(value) || !same_name(value, keys.prefill)) return false;
    } else {
      return false;
    }
  }
  return true;
}

bool force_generic() {
  const char* value = std::getenv("FLAG_ATTN_FORCE_GENERIC");
  return value && (strcasecmp(value, "1") == 0 || strcasecmp(value, "true") == 0 ||
                   strcasecmp(value, "yes") == 0 || strcasecmp(value, "on") == 0);
}

bool hooks_enabled(const py::object& hook, const py::object& calls_name) {
  if (hook.is_none()) return false;
  PyObject* calls = PyObject_GetAttr(hook.ptr(), calls_name.ptr());
  if (calls == nullptr) {
    if (!PyErr_ExceptionMatches(PyExc_AttributeError)) throw py::error_already_set();
    PyErr_Clear();
    return true;
  }
  const auto list = py::reinterpret_steal<py::object>(calls);
  return !PyList_CheckExact(list.ptr()) || PyList_GET_SIZE(list.ptr()) != 0;
}

class ShortPrefill {
 public:
  ShortPrefill(py::object fallback, py::object initialize, py::object runtime, py::object device)
      : fallback_(std::move(fallback)), initialize_(std::move(initialize)),
        runtime_(std::move(runtime)),
        is_hygon_(same_name(device.attr(names_.vendor_name).ptr(), names_.hygon)) {}

  PyObject* call(PyObject* const* args, size_t nargsf, PyObject* names) {
    if (is_hygon_ && PyVectorcall_NARGS(nargsf) == 4 && getpid() == pid_ &&
        !force_generic() &&
        !c10::impl::dispatch_mode_enabled() && !at::impl::torch_function_mode_enabled()) {
      py::object result = try_prefill(args, names);
      if (!result.is_none()) return result.release().ptr();
    }
    return PyObject_Vectorcall(fallback_.ptr(), args, nargsf, names);
  }

  int traverse(visitproc visit, void* arg) const {
    Py_VISIT(fallback_.ptr());
    Py_VISIT(initialize_.ptr());
    Py_VISIT(runtime_.ptr());
    for (const auto& kernel : kernels_) {
      Py_VISIT(kernel.compiled.ptr());
      Py_VISIT(kernel.pre_run_hooks.ptr());
    }
    return 0;
  }

 private:
  py::object try_prefill(PyObject* const* args, PyObject* names) {
    for (size_t i = 0; i < 4; ++i) {
      if (!THPVariable_CheckExact(args[i])) return py::none();
    }
    const auto& q = THPVariable_Unpack(args[0]);
    if (!q.is_cuda() || q.get_device() != 0 || q.dim() != 4) return py::none();
    const int index = kernel_index(q.size(0), q.size(1), q.size(2), q.size(3));
    if (index < 0) return py::none();
    const double scale = q.size(3) == 128 ? kScale128 : (q.size(3) == 100 ? kScale100 : kScale64);
    if (!has_default_options(args + 4, names, scale, names_)) return py::none();
    const int64_t kv_heads = index == 8 ? 8 : (index >= 3 ? 2 : q.size(2));
    const std::array<int64_t, 4> kv_sizes = {q.size(0), q.size(1), kv_heads, q.size(3)};
    const bool grad = at::GradMode::is_enabled();
    const void* inputs[4];
    for (size_t i = 0; i < 4; ++i) {
      const auto& tensor = THPVariable_Unpack(args[i]);
      const auto sizes = i < 2 ? q.sizes() : at::IntArrayRef(kv_sizes);
      if (tensor.device() != q.device() || tensor.scalar_type() != at::kBFloat16 ||
          tensor.sizes() != sizes || !tensor.is_contiguous() ||
          tensor.is_neg() || tensor.is_conj() || (grad && tensor.requires_grad())) return py::none();
      inputs[i] = tensor.const_data_ptr();
      if ((reinterpret_cast<uintptr_t>(inputs[i]) & 15) != 0) return py::none();
    }
    if (hooks_enabled(runtime_.attr(names_.launch_enter_hook), names_.calls) ||
        hooks_enabled(runtime_.attr(names_.launch_exit_hook), names_.calls)) return py::none();
    Kernel& kernel = kernels_[index];
    if (!kernel.function) {
      const py::object result = initialize_(index, py::make_tuple(
          py::handle(args[0]), py::handle(args[1]), py::handle(args[2]), py::handle(args[3])));
      if (result.is_none()) return py::none();
      const auto spec = py::cast<py::tuple>(result);
      if (!kernel.function) {
        kernel = {reinterpret_cast<hipFunction_t>(spec[0].cast<uintptr_t>()),
                  spec[1].cast<unsigned>(), spec[2].cast<unsigned>(),
                  spec[3].cast<unsigned>(), spec[4].cast<unsigned>(),
                  spec[5].cast<bool>(), spec[6], spec[7]};
      }
    }
    if (py::len(kernel.pre_run_hooks) != 0) return py::none();
    return launch(kernel, q, inputs, static_cast<float>(scale));
  }

  static py::object launch(const Kernel& kernel, const at::Tensor& q, const void** inputs, float scale) {
    auto output = at::Tensor(at::detail::empty_generic(
        q.sizes(), c10::cuda::CUDACachingAllocator::get(),
        c10::DispatchKeySet(c10::DispatchKey::CUDA), at::kBFloat16, std::nullopt));
    void* op = output.mutable_data_ptr();
    void* scratch = nullptr;
    int length = static_cast<int>(q.size(1));
    void* full[] = {&inputs[0], &inputs[1], &inputs[2], &inputs[3], &op, &op, &op, &op, &op,
                    &scale, &length, &scratch, &scratch};
    void* compact[] = {&inputs[0], &inputs[1], &inputs[2], &inputs[3], &op,
                       &scale, &length, &scratch, &scratch};
    const auto stream = c10::hip::getCurrentHIPStream(0).stream();
    const auto status = hipModuleLaunchKernel(
        kernel.function, kernel.blocks_x, kernel.blocks_y, 1, kernel.threads, 1, 1,
        kernel.shared, stream, kernel.compact ? compact : full, nullptr);
    TORCH_CHECK(status == hipSuccess, "Parallax HIP launch failed: ", hipGetErrorString(status));
    return py::reinterpret_steal<py::object>(THPVariable_Wrap(std::move(output)));
  }

  py::object fallback_;
  py::object initialize_;
  py::object runtime_;
  PrefillNames names_;
  const bool is_hygon_;
  pid_t pid_ = getpid();
  std::array<Kernel, 9> kernels_;
};

struct PrefillCallable {
  PyObject_HEAD
  vectorcallfunc invoke;
  PyObject* dict;
  ShortPrefill* implementation;
};

PyObject* vectorcall(PyObject* callable, PyObject* const* args, size_t nargsf, PyObject* names) {
  auto* self = reinterpret_cast<PrefillCallable*>(callable);
  if (self->implementation == nullptr) {
    PyErr_SetString(PyExc_RuntimeError, "Parallax launcher is uninitialized");
    return nullptr;
  }
  try {
    return self->implementation->call(args, nargsf, names);
  } catch (py::error_already_set& error) {
    error.restore();
    return nullptr;
  } catch (const std::exception& error) {
    PyErr_SetString(PyExc_RuntimeError, error.what());
    return nullptr;
  }
}

int traverse(PrefillCallable* self, visitproc visit, void* arg) {
  Py_VISIT(Py_TYPE(self));
  Py_VISIT(self->dict);
  return self->implementation == nullptr ? 0 : self->implementation->traverse(visit, arg);
}

int clear(PrefillCallable* self) {
  delete std::exchange(self->implementation, nullptr);
  Py_CLEAR(self->dict);
  return 0;
}

void deallocate(PrefillCallable* self) {
  auto* type = Py_TYPE(self);
  PyObject_GC_UnTrack(self);
  clear(self);
  type->tp_free(self);
  Py_DECREF(type);
}

PyMemberDef members[] = {
    {"__vectorcalloffset__", Py_T_PYSSIZET, offsetof(PrefillCallable, invoke), Py_READONLY, nullptr},
    {"__dictoffset__", Py_T_PYSSIZET, offsetof(PrefillCallable, dict), Py_READONLY, nullptr},
    {nullptr},
};
PyType_Slot slots[] = {
    {Py_tp_call, reinterpret_cast<void*>(PyVectorcall_Call)},
    {Py_tp_members, members},
    {Py_tp_traverse, reinterpret_cast<void*>(traverse)},
    {Py_tp_clear, reinterpret_cast<void*>(clear)},
    {Py_tp_dealloc, reinterpret_cast<void*>(deallocate)},
    {0, nullptr},
};

PyType_Spec type_spec = {
    "flag_attn_parallax_short_hip_api.PrefillCallable", sizeof(PrefillCallable), 0,
    Py_TPFLAGS_DEFAULT | Py_TPFLAGS_HAVE_VECTORCALL | Py_TPFLAGS_HAVE_GC | Py_TPFLAGS_DISALLOW_INSTANTIATION,
    slots,
};
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  const auto type = py::reinterpret_steal<py::object>(PyType_FromSpec(&type_spec));
  if (!type) throw py::error_already_set();
  m.def("ShortPrefill", [type](py::object fallback, py::object initialize,
                              py::object runtime, py::object device) {
    auto impl = std::make_unique<ShortPrefill>(
        std::move(fallback), std::move(initialize), std::move(runtime), std::move(device));
    auto* cls = reinterpret_cast<PyTypeObject*>(type.ptr());
    auto* self = reinterpret_cast<PrefillCallable*>(cls->tp_alloc(cls, 0));
    if (!self) throw py::error_already_set();
    self->invoke = vectorcall;
    self->implementation = impl.release();
    return py::reinterpret_steal<py::object>(reinterpret_cast<PyObject*>(self));
  });
}
