#include "checkpoint.hpp"
#include "runner.hpp"

#include <gufo/ext/generated/nemochonk_constants.hpp>
#include <gufo/ext/registry.hpp>
#include <gufo/ext/text.hpp>

void nemochonk_provider_register(gufo::ext::Registry& registry) {
  auto info = gufo::ext::generated::extension_nemochonk::kProvider_nemochonk_nano;
  info.available = true;
  info.unavailable_reason.clear();
  registry.AddProvider(std::move(info));
  registry.AddTextProvider({
      .id = "nemochonk-nano",
      .probe = &nemochonk::Probe,
      .create = &nemochonk::CreateRunner,
  });
}
