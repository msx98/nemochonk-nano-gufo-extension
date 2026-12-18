#!/bin/sh
set -eu
ext=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
gufo=${GUFO_SOURCE:-/app/gufo/volumes/gufo-latest}
build=${GUFO_BUILD:-$gufo/build/release}
tokenizer=${NEMOCHONK_TEKKEN:-/home/models/mistralai/NemoChonk-Nano-95B-A7B-Preview/tekken.json}
mkdir -p "$ext/build"
c++ -std=c++23 -O2 -Wall -Wextra -I"$gufo/include" -I"$gufo" "$ext/src/chat_template.cpp" "$ext/src/tokenizer.cpp" "$ext/src/pretokenizer.cpp" "$ext/src/unicode.cpp" "$ext/src/unicode_tables.cpp" "$ext/tools/chat_template_test.cpp" "$build/libgufo_json.a" "$build/src/platform/ffi/rust_bundle/cargo/release/libgufo_rust.a" -ldl -lpthread -lm -o "$ext/build/chat_template_test"
"$ext/build/chat_template_test" "$tokenizer" "$ext/tools/fixtures/mistral_v15_chat.json"
