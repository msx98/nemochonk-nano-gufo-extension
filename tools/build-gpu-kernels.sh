#!/bin/sh
set -eu
ext=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
out=${NEMOCHONK_GPU_LIBDIR:-$ext/build}
mkdir -p "$out"
case "${1:-both}" in
  hip|both)
    "${HIPCC:-/opt/rocm/bin/hipcc}" -std=c++17 -O3 --offload-arch=gfx1151 -fPIC -shared -x hip "$ext/src/device_kernels.cu" -o "$out/libnemochonk_hip.so" -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib -lrocblas
    "${HIPCC:-/opt/rocm/bin/hipcc}" -std=c++17 -O3 --offload-arch=gfx1151 -fPIC -shared -x hip "$ext/src/vision_kernels.cu" -o "$out/libnemochonk_vision_hip.so"
    "${HIPCC:-/opt/rocm/bin/hipcc}" -std=c++17 -O3 --offload-arch=gfx1151 -fPIC -shared -x hip "$ext/src/grouped_moe_kernels.cu" -o "$out/libnemochonk_grouped_hip.so"
    ;;
esac
case "${1:-both}" in
  cuda|both)
    "${NVCC:-/usr/local/cuda/bin/nvcc}" -std=c++17 -O3 -arch=sm_89 -Xcompiler=-fPIC --shared "$ext/src/device_kernels.cu" -o "$out/libnemochonk_cuda.so" -L/usr/local/cuda/lib64 -Xlinker=-rpath,/usr/local/cuda/lib64 -lcublas
    "${NVCC:-/usr/local/cuda/bin/nvcc}" -std=c++17 -O3 -arch=sm_89 -Xcompiler=-fPIC --shared "$ext/src/vision_kernels.cu" -o "$out/libnemochonk_vision_cuda.so"
    "${NVCC:-/usr/local/cuda/bin/nvcc}" -std=c++17 -O3 -arch=sm_89 -Xcompiler=-fPIC --shared "$ext/src/grouped_moe_kernels.cu" -o "$out/libnemochonk_grouped_cuda.so"
    ;;
esac
