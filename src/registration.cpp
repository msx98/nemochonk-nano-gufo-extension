#include "tool_dialect.hpp"

#include <gufo/ext/registry.hpp>
#include <gufo/ext/text.hpp>

void nemochonk_register(gufo::ext::Registry&) {
  gufo::ext::RegisterToolDialect(nemochonk::MakeMistralToolDialect());
}
