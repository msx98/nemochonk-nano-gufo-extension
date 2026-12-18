#pragma once
#include "tokenizer.hpp"

#include <gufo/ext/text.hpp>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace nemochonk::chat_template {

enum class PieceKind : std::uint8_t { kSpecial, kText, kContent };

struct Piece {
  PieceKind kind{PieceKind::kText};
  std::string text;
  std::size_t message_index{0};
  std::size_t begin{0};
  std::size_t end{0};
};

[[nodiscard]] std::string_view ReasoningEffortName(
    const gufo::ext::ChatRequest& request);

[[nodiscard]] constexpr std::string_view ReasoningOpen() { return "[THINK]"; }

[[nodiscard]] constexpr std::string_view ReasoningClose() {
  return "[/THINK]";
}

[[nodiscard]] gufo::ext::InitialOutputState InitialOutputState(
    const gufo::ext::ChatRequest& request);

[[nodiscard]] gufo::ext::ReasoningMarkup ReasoningDelimiters();

[[nodiscard]] gufo::ext::ReasoningTags ReasoningBudgetTags();

[[nodiscard]] bool Render(const gufo::ext::ChatRequest& request,
                          std::vector<Piece>* pieces,
                          std::string* error = nullptr);

[[nodiscard]] TokenId RequireSpecial(const TekkenTokenizer& tokenizer,
                                     std::string_view token);

[[nodiscard]] std::optional<std::vector<TokenId>> RenderAndTokenize(
    const TekkenTokenizer& tokenizer, const gufo::ext::ChatRequest& request);

}  // namespace nemochonk::chat_template
