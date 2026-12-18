#pragma once
#include <memory>
#include <string>

#include <gufo/ext/text.hpp>

namespace nemochonk {
std::shared_ptr<gufo::ext::TextModelRunner> CreateRunner(
    const gufo::ext::TextRunnerOptions& options, std::string* error);
}  // namespace nemochonk
