#!/bin/sh
set -eu
ext=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
gufo=${GUFO_SOURCE:-/app/gufo/volumes/gufo-latest}
build=${GUFO_BUILD:-$gufo/build/release}
mkdir -p "$ext/build"
c++ -std=c++23 -O2 -Wall -Wextra -I"$gufo/include" -I"$gufo" \
  "$ext/src/checkpoint.cpp" "$ext/src/reference.cpp" "$ext/src/residency.cpp" "$ext/tools/reference_test.cpp" \
  "$build/libgufo_safetensors.a" "$build/libgufo_json.a" \
  "$build/src/platform/os/libgufo_platform.a" \
  "$build/src/platform/ffi/rust_bundle/cargo/release/libgufo_rust.a" \
  -ldl -lpthread -lm -o "$ext/build/reference-test"
