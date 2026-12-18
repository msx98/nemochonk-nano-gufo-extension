#include "tokenizer.hpp"
#include "pretokenizer.hpp"

#include <gufo/ext/json.hpp>

#include <algorithm>
#include <array>
#include <fstream>
#include <queue>
#include <stdexcept>
#include <utility>

namespace nemochonk {
namespace {
std::string DecodeBase64(std::string_view in) {
  const auto value = [](char c) -> int {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+') return 62;
    if (c == '/') return 63;
    return -1;
  };
  std::string out;
  out.reserve(in.size() * 3 / 4);
  std::uint32_t bits = 0;
  int count = 0;
  for (const char c : in) {
    if (c == '=') break;
    const int v = value(c);
    if (v < 0) continue;
    bits = (bits << 6) | static_cast<std::uint32_t>(v);
    count += 6;
    if (count >= 8) {
      count -= 8;
      out.push_back(static_cast<char>((bits >> count) & 0xFF));
    }
  }
  return out;
}
std::string ReadText(const std::filesystem::path& path) {
  std::ifstream stream(path, std::ios::binary);
  if (!stream) throw std::runtime_error("cannot open " + path.string());
  stream.seekg(0, std::ios::end);
  const auto size = stream.tellg();
  if (size <= 0 || size > (128u << 20))
    throw std::runtime_error("invalid tokenizer size: " + path.string());
  std::string text(static_cast<std::size_t>(size), '\0');
  stream.seekg(0, std::ios::beg);
  if (!stream.read(text.data(), static_cast<std::streamsize>(text.size())))
    throw std::runtime_error("cannot read " + path.string());
  return text;
}
}  // namespace

std::unique_ptr<TekkenTokenizer> TekkenTokenizer::Load(
    const std::filesystem::path& path, std::string* error) {
  try {
    if (error != nullptr) error->clear();
    const auto root = gufo::json::parse(ReadText(path));
    const auto* vocab = root.find("vocab");
    const auto* special = root.find("special_tokens");
    if (vocab == nullptr || !vocab->is_array() || special == nullptr ||
        !special->is_array())
      throw std::runtime_error("missing Tekken vocab or special_tokens");
    auto tok = std::unique_ptr<TekkenTokenizer>(new TekkenTokenizer());
    tok->bytes_.resize(262144);
    tok->ranks_.reserve(vocab->size() * 2);
    tok->special_first_byte_.assign(256, 0);
    std::fill(std::begin(tok->byte_token_), std::end(tok->byte_token_),
              kInvalidToken);
    for (std::size_t i = 0; i < special->size() && i < 1000; ++i) {
      const auto& item = special->items()[i];
      const auto text = item.member_str("token_str");
      tok->bytes_[i] = text;
      tok->specials_.emplace_back(text, static_cast<TokenId>(i));
      if (!text.empty())
        tok->special_first_byte_[static_cast<unsigned char>(text[0])] = 1;
    }
    std::sort(tok->specials_.begin(), tok->specials_.end(),
              [](const auto& a, const auto& b) {
                return a.first.size() > b.first.size();
              });
    for (const auto& item : vocab->items()) {
      const auto rank = item.member_size("rank", static_cast<std::size_t>(-1));
      if (rank >= 261144)
        throw std::runtime_error("invalid Tekken vocab rank");
      const auto id = static_cast<TokenId>(1000 + rank);
      const auto raw = DecodeBase64(item.member_str("token_bytes"));
      tok->bytes_[id] = raw;
      tok->ranks_.emplace(raw, static_cast<std::uint32_t>(rank));
      if (raw.size() == 1)
        tok->byte_token_[static_cast<unsigned char>(raw[0])] = id;
    }
    for (int b = 0; b < 256; ++b)
      if (tok->byte_token_[b] == kInvalidToken)
        throw std::runtime_error("Tekken missing byte token");
    return tok;
  } catch (const std::exception& e) {
    if (error != nullptr) *error = e.what();
    return nullptr;
  }
}

std::optional<TokenId> TekkenTokenizer::FindSpecial(
    std::string_view text) const {
  for (const auto& [s, id] : specials_)
    if (s == text) return id;
  return std::nullopt;
}

void TekkenTokenizer::BpePiece(std::string_view piece,
                               std::vector<TokenId>* out) const {
  const std::size_t n = piece.size();
  if (n == 1) {
    out->push_back(byte_token_[static_cast<unsigned char>(piece[0])]);
    return;
  }
  const auto exact = ranks_.find(std::string(piece));
  if (exact != ranks_.end()) {
    out->push_back(1000 + exact->second);
    return;
  }
  struct Node {
    TokenId id;
    std::int32_t prev;
    std::int32_t next;
    bool alive;
  };
  std::vector<Node> nodes(n);
  for (std::size_t i = 0; i < n; ++i) {
    nodes[i] = {byte_token_[static_cast<unsigned char>(piece[i])],
                static_cast<std::int32_t>(i) - 1,
                i + 1 < n ? static_cast<std::int32_t>(i + 1) : -1, true};
  }
  struct Cand {
    std::uint32_t rank;
    std::int32_t left;
    TokenId l;
    TokenId r;
    TokenId merged;
    bool operator>(const Cand& o) const {
      return rank != o.rank ? rank > o.rank : left > o.left;
    }
  };
  std::priority_queue<Cand, std::vector<Cand>, std::greater<>> heap;
  const auto push = [&](std::int32_t left) {
    if (left < 0) return;
    const auto right = nodes[left].next;
    if (right < 0) return;
    std::string pair = bytes_[nodes[left].id] + bytes_[nodes[right].id];
    const auto it = ranks_.find(pair);
    if (it != ranks_.end())
      heap.push({it->second, left, nodes[left].id, nodes[right].id,
                 static_cast<TokenId>(1000 + it->second)});
  };
  for (std::size_t i = 0; i + 1 < n; ++i)
    push(static_cast<std::int32_t>(i));
  while (!heap.empty()) {
    const Cand c = heap.top();
    heap.pop();
    if (!nodes[c.left].alive) continue;
    const auto right = nodes[c.left].next;
    if (right < 0 || !nodes[right].alive || nodes[c.left].id != c.l ||
        nodes[right].id != c.r)
      continue;
    nodes[c.left].id = c.merged;
    nodes[right].alive = false;
    nodes[c.left].next = nodes[right].next;
    if (nodes[right].next >= 0) nodes[nodes[right].next].prev = c.left;
    push(nodes[c.left].prev);
    push(c.left);
  }
  for (std::int32_t i = 0; i >= 0; i = nodes[i].next)
    if (nodes[i].alive) out->push_back(nodes[i].id);
}

void TekkenTokenizer::EncodeOrdinary(std::string_view text,
                                     std::vector<TokenId>* out) const {
  std::vector<std::pair<std::uint32_t, std::uint32_t>> pieces;
  SplitPieces(text, &pieces);
  for (const auto& [first, last] : pieces)
    BpePiece(text.substr(first, last - first), out);
}

void TekkenTokenizer::Encode(std::string_view text, bool parse_special,
                             std::vector<TokenId>* out) const {
  if (!parse_special) {
    EncodeOrdinary(text, out);
    return;
  }
  std::size_t segment = 0, i = 0;
  while (i < text.size()) {
    if (!special_first_byte_[static_cast<unsigned char>(text[i])]) {
      ++i;
      continue;
    }
    const std::pair<std::string, TokenId>* hit = nullptr;
    for (const auto& s : specials_) {
      if (text.compare(i, s.first.size(), s.first) == 0) {
        hit = &s;
        break;
      }
    }
    if (hit == nullptr) {
      ++i;
      continue;
    }
    if (i > segment) EncodeOrdinary(text.substr(segment, i - segment), out);
    out->push_back(hit->second);
    i += hit->first.size();
    segment = i;
  }
  if (segment < text.size()) EncodeOrdinary(text.substr(segment), out);
}

std::vector<TokenId> TekkenTokenizer::Encode(std::string_view text,
                                             bool parse_special) const {
  std::vector<TokenId> out;
  Encode(text, parse_special, &out);
  return out;
}

std::string_view TekkenTokenizer::TokenBytes(TokenId id) const {
  return id < bytes_.size() ? std::string_view(bytes_[id]) : std::string_view();
}

std::string TekkenTokenizer::Decode(const std::vector<TokenId>& ids) const {
  std::string out;
  for (const auto id : ids) out.append(TokenBytes(id));
  return out;
}
}  // namespace nemochonk
