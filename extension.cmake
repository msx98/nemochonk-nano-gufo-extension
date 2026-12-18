gufo_extension_target(
  NAME gufo_nemochonk
  SOURCES src/checkpoint.cpp src/reference.cpp src/residency.cpp src/registration.cpp src/tool_dialect.cpp
  LINK_LIBRARIES gufo_ext_runtime
)

gufo_extension_target(
  NAME gufo_nemochonk_gpu
  SOURCES
    src/gpu_allocators.cpp
    src/forward.cpp
    src/mtp.cpp
    src/provider.cpp
    src/runner.cpp
    src/chat_template.cpp
    src/vision.cpp
    src/tokenizer.cpp
    src/pretokenizer.cpp
    src/unicode.cpp
    src/unicode_tables.cpp
  LINK_LIBRARIES gufo_nemochonk gufo_ext_runtime gufo_ext_cache hip::host
)
