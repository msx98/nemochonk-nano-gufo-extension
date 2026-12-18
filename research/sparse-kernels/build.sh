#!/bin/sh
set -eu
ext=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
out=${NEMOCHONK_BUILD_DIR:-$ext/build}
mkdir -p "$out"
case "${1:-hip}" in
  hip)
    c++ -std=c++20 -O2 -Wall -Wextra -D__HIP_PLATFORM_AMD__ -I"$ext/src" -I/opt/rocm/include \
      "$ext/research/sparse-kernels/sparse_bench.cpp" \
      -L"$out" -Wl,-rpath,"$out" -lnemochonk_hip \
      -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib -lamdhip64 \
      -o "$out/sparse-bench-hip"
    c++ -std=c++20 -O2 -Wall -Wextra -D__HIP_PLATFORM_AMD__ -I"$ext/src" -I/opt/rocm/include \
      "$ext/research/sparse-kernels/sparse_verify.cpp" \
      -L"$out" -Wl,-rpath,"$out" -lnemochonk_hip \
      -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib -lamdhip64 \
      -o "$out/sparse-verify-hip"
    ;;
  cuda)
    c++ -std=c++20 -O2 -Wall -Wextra -DPREFILL_CUDA -I"$ext/src" -I/usr/local/cuda/include \
      "$ext/research/sparse-kernels/sparse_bench.cpp" \
      -L"$out" -Wl,-rpath,"$out" -lnemochonk_cuda \
      -L/usr/local/cuda/lib64 -Wl,-rpath,/usr/local/cuda/lib64 -lcudart \
      -o "$out/sparse-bench-cuda"
    c++ -std=c++20 -O2 -Wall -Wextra -DPREFILL_CUDA -I"$ext/src" -I/usr/local/cuda/include \
      "$ext/research/sparse-kernels/sparse_verify.cpp" \
      -L"$out" -Wl,-rpath,"$out" -lnemochonk_cuda \
      -L/usr/local/cuda/lib64 -Wl,-rpath,/usr/local/cuda/lib64 -lcudart \
      -o "$out/sparse-verify-cuda"
    ;;
esac
