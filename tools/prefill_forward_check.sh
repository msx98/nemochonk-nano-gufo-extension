#!/bin/sh
set -eu
ext=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
gufo=${GUFO_SOURCE:-/app/gufo/volumes/gufo-latest}
build=${GUFO_BUILD:-$gufo/build/release}
mkdir -p "$ext/build"
c++ -std=c++23 -O2 -Wall -Wextra -D__HIP_PLATFORM_AMD__ -I"$gufo/include" -I"$gufo" -I/opt/rocm/include \
  "$ext/src/checkpoint.cpp" "$ext/src/reference.cpp" "$ext/src/residency.cpp" \
  "$ext/src/gpu_allocators.cpp" "$ext/src/forward.cpp" "$ext/src/mtp.cpp" "$ext/tools/prefill_forward_check.cpp" \
  "$build/libgufo_safetensors.a" "$build/libgufo_json.a" \
  "$build/src/platform/os/libgufo_platform.a" \
  "$build/src/platform/ffi/rust_bundle/cargo/release/libgufo_rust.a" \
  -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib -lamdhip64 \
  -ldl -lpthread -lm -o "$ext/build/prefill-forward-check"
