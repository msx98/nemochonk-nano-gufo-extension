#pragma once
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace nemochonk {
using TokenId = std::uint32_t;
inline constexpr TokenId kInvalidToken = 0xFFFFFFFFu;
class TekkenTokenizer {
 public:
  static std::unique_ptr<TekkenTokenizer> Load(
      const std::filesystem::path& path, std::string* error = nullptr);
  [[nodiscard]] std::vector<TokenId> Encode(std::string_view text,
                                            bool parse_special = true) const;
  void Encode(std::string_view text, bool parse_special,
              std::vector<TokenId>* out) const;
  void EncodeOrdinary(std::string_view text, std::vector<TokenId>* out) const;
  [[nodiscard]] std::string Decode(const std::vector<TokenId>& ids) const;
  [[nodiscard]] std::string_view TokenBytes(TokenId id) const;
  [[nodiscard]] std::size_t VocabSize() const { return 262144; }
  [[nodiscard]] bool IsSpecial(TokenId id) const { return id < 1000; }
  [[nodiscard]] bool IsStop(TokenId id) const { return id == 2; }
  [[nodiscard]] std::optional<TokenId> FindSpecial(std::string_view text) const;
  [[nodiscard]] TokenId eos_id() const { return 2; }
  [[nodiscard]] TokenId bos_id() const { return 1; }
 private:
  TekkenTokenizer() = default;
  void BpePiece(std::string_view piece, std::vector<TokenId>* out) const;
  std::vector<std::string> bytes_;
  std::unordered_map<std::string, std::uint32_t> ranks_;
  std::vector<std::pair<std::string, TokenId>> specials_;
  std::vector<std::uint8_t> special_first_byte_;
  TokenId byte_token_[256]{};
};
}  // namespace nemochonk
