#!/bin/sh
set -eu
perf=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
wt=$(CDPATH= cd -- "$perf/../.." && pwd)
gufo=${GUFO_SOURCE:-/app/gufo/volumes/gufo-latest}
build=${GUFO_BUILD:-$gufo/build/release}
mkdir -p "$perf/build"
c++ -std=c++23 -O2 -Wall -Wextra -I"$gufo/include" -I"$gufo" \
  "$wt/src/checkpoint.cpp" "$wt/src/reference.cpp" "$wt/src/residency.cpp" "$perf/route_edge_test.cpp" \
  "$build/libgufo_safetensors.a" "$build/libgufo_json.a" \
  "$build/src/platform/os/libgufo_platform.a" \
  "$build/src/platform/ffi/rust_bundle/cargo/release/libgufo_rust.a" \
  -ldl -lpthread -lm -o "$perf/build/route-edge-test"
"$perf/build/route-edge-test"
