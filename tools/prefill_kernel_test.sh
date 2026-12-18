#!/bin/sh
set -eu
ext=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
out=${NEMOCHONK_BUILD_DIR:-$ext/build}
mkdir -p "$out"
case "${1:-hip}" in
  hip)
    c++ -std=c++20 -O2 -Wall -Wextra -D__HIP_PLATFORM_AMD__ -I"$ext/src" -I/opt/rocm/include \
      "$ext/tools/prefill_kernel_test.cpp" \
      -L"$out" -Wl,-rpath,"$out" -lnemochonk_hip \
      -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib -lamdhip64 \
      -o "$out/prefill-kernel-test"
    ;;
  cuda)
    c++ -std=c++20 -O2 -Wall -Wextra -DPREFILL_CUDA -I"$ext/src" -I/usr/local/cuda/include \
      "$ext/tools/prefill_kernel_test.cpp" \
      -L"$out" -Wl,-rpath,"$out" -lnemochonk_cuda \
      -L/usr/local/cuda/lib64 -Wl,-rpath,/usr/local/cuda/lib64 -lcudart \
      -o "$out/prefill-kernel-test-cuda"
    ;;
esac
