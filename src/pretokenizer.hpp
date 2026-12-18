#pragma once
#include <cstdint>
#include <string_view>
#include <utility>
#include <vector>

namespace nemochonk {
void SplitPieces(std::string_view text,
                 std::vector<std::pair<std::uint32_t, std::uint32_t>>* out);
}  // namespace nemochonk
