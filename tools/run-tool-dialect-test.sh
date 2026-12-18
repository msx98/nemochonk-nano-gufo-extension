#!/bin/sh
set -eu
ext=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
gufo=${GUFO_SOURCE:-/app/gufo/volumes/gufo-latest}
build=${GUFO_BUILD:-$gufo/build/release}
mkdir -p "$ext/build/tool-dialect"
include=-I"$build/sdk/include"
if [ -d "$build/sdk/support" ]; then
  include="$include -I$build/sdk/support"
fi
c++ -std=c++23 -O2 -Wall -Wextra $include \
  "$ext/src/tool_dialect.cpp" "$ext/src/registration.cpp" \
  "$ext/tools/tool_dialect_test.cpp" \
  ${GUFO_TOOL_DIALECT_EXTRA_OBJECTS:-} \
  -Wl,--start-group "$build/src/ext/libgufo_ext_runtime.a" \
  "$build/src/ext/libgufo_logging.a" "$build/src/runtime/cache/libgufo_cache.a" \
  "$build/libgufo_core.a" "$build/libgufo_json.a" \
  "$build/libgufo_safetensors.a" "$build/src/platform/os/libgufo_platform.a" \
  "$build/src/platform/ffi/rust_bundle/cargo/release/libgufo_rust.a" \
  "$build/src/runtime/mem/libgufo_mem.a" "$build/src/runtime/sched/libgufo_sched.a" \
  -Wl,--end-group \
  -L/app/gufo/deps/sysroot/usr/lib/x86_64-linux-gnu \
  -L/home/ubuntu/gufo/deps/sysroot/usr/lib/x86_64-linux-gnu \
  -licui18n -licuuc -licudata -lwebp -ldl -lpthread -lm -fopenmp \
  -o "$ext/build/tool-dialect/tool_dialect_test"
"$ext/build/tool-dialect/tool_dialect_test"
