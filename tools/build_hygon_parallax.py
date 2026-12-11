#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import argparse
import os
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description="Build the optional Hygon Parallax Prefill HIP launcher.")
    parser.add_argument("--build-dir", required=True, type=Path)
    parser.add_argument("--dtk", type=Path, default=Path(os.getenv("ROCM_HOME", "/opt/dtk")))
    opts = parser.parse_args()
    # cpp_extension detects the HIP toolchain when it is imported.
    os.environ["ROCM_HOME"] = str(opts.dtk)
    from torch.utils.cpp_extension import load

    repo = Path(__file__).resolve().parent.parent
    source = repo / "src/flag_attn/runtime/backend/_hygon/FLA/parallax/short_prefill_launch.cpp"
    build = opts.build_dir.resolve()
    build.mkdir(parents=True, exist_ok=True)
    libdir = opts.dtk / "lib"
    load(
        name="flag_attn_parallax_short_hip_api", sources=[str(source)],
        extra_cflags=["-O3", "-D__HIP_PLATFORM_AMD__"],
        extra_include_paths=[str(opts.dtk / "include")],
        extra_ldflags=["-lc10_hip", "-ltorch_hip", f"-L{libdir}", "-lamdhip64", f"-Wl,-rpath,{libdir}"],
        with_cuda=False, build_directory=str(build), verbose=True,
    )


if __name__ == "__main__":
    main()
