#include "tool_dialect.hpp"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace nemochonk {
namespace {

constexpr std::string_view kMarker = "[TOOL_CALLS]";
constexpr std::string_view kArgs = "[ARGS]";
constexpr int kMaxDepth = 64;

enum class Read { kOk, kShort, kBad };

bool IsSpace(char value) {
  return value == ' ' || value == '\t' || value == '\n' || value == '\r';
}

int HexDigit(char value) {
  if (value >= '0' && value <= '9')
    return value - '0';
  if (value >= 'a' && value <= 'f')
    return value - 'a' + 10;
  if (value >= 'A' && value <= 'F')
    return value - 'A' + 10;
  return -1;
}

Read ReadHex4(std::string_view text, std::size_t at, std::uint32_t* value) {
  std::uint32_t result = 0;
  for (std::size_t i = 0; i < 4; ++i) {
    if (at + i >= text.size())
      return Read::kShort;
    const int digit = HexDigit(text[at + i]);
    if (digit < 0)
      return Read::kBad;
    result = (result << 4) | static_cast<std::uint32_t>(digit);
  }
  *value = result;
  return Read::kOk;
}

void AppendUtf8(std::string* out, std::uint32_t code) {
  if (code <= 0x7F) {
    out->push_back(static_cast<char>(code));
  } else if (code <= 0x7FF) {
    out->push_back(static_cast<char>(0xC0 | (code >> 6)));
    out->push_back(static_cast<char>(0x80 | (code & 0x3F)));
  } else if (code <= 0xFFFF) {
    out->push_back(static_cast<char>(0xE0 | (code >> 12)));
    out->push_back(static_cast<char>(0x80 | ((code >> 6) & 0x3F)));
    out->push_back(static_cast<char>(0x80 | (code & 0x3F)));
  } else {
    out->push_back(static_cast<char>(0xF0 | (code >> 18)));
    out->push_back(static_cast<char>(0x80 | ((code >> 12) & 0x3F)));
    out->push_back(static_cast<char>(0x80 | ((code >> 6) & 0x3F)));
    out->push_back(static_cast<char>(0x80 | (code & 0x3F)));
  }
}

class JsonReader {
 public:
  JsonReader(std::string_view text, std::size_t position, bool partial)
      : text_(text), pos_(position), partial_(partial) {}

  [[nodiscard]] std::size_t pos() const { return pos_; }

  Read Arguments(std::vector<gufo::ext::ScannedToolArgument>* arguments,
                 std::optional<gufo::ext::ScannedToolArgument>* unfinished) {
    Read read = Skip();
    if (read != Read::kOk)
      return read;
    if (text_[pos_] != '{')
      return Read::kBad;
    ++pos_;
    read = Skip();
    if (read != Read::kOk)
      return read;
    if (text_[pos_] == '}') {
      ++pos_;
      return Read::kOk;
    }
    while (true) {
      read = Member(arguments, unfinished);
      if (read != Read::kOk)
        return read;
      read = Skip();
      if (read != Read::kOk)
        return read;
      if (text_[pos_] == '}') {
        ++pos_;
        return Read::kOk;
      }
      if (text_[pos_] != ',')
        return Read::kBad;
      ++pos_;
      read = Skip();
      if (read != Read::kOk)
        return read;
    }
  }

 private:
  Read Skip() {
    while (pos_ < text_.size() && IsSpace(text_[pos_]))
      ++pos_;
    return pos_ < text_.size() ? Read::kOk : Read::kShort;
  }

  std::string Trimmed(std::size_t begin, std::size_t end) const {
    while (begin < end && IsSpace(text_[begin]))
      ++begin;
    while (end > begin && IsSpace(text_[end - 1]))
      --end;
    return std::string(text_.substr(begin, end - begin));
  }

  Read Append(std::vector<gufo::ext::ScannedToolArgument>* arguments,
              gufo::ext::ScannedToolArgument argument) {
    if (arguments == nullptr)
      return Read::kOk;
    for (auto& existing : *arguments) {
      if (existing.name != argument.name)
        continue;
      if (existing.value == argument.value &&
          existing.is_string == argument.is_string)
        return Read::kOk;
      return Read::kBad;
    }
    arguments->push_back(std::move(argument));
    return Read::kOk;
  }

  Read Member(std::vector<gufo::ext::ScannedToolArgument>* arguments,
              std::optional<gufo::ext::ScannedToolArgument>* unfinished) {
    if (text_[pos_] != '"')
      return Read::kBad;
    std::string key;
    Read read = String(&key);
    if (read != Read::kOk)
      return read;
    read = Skip();
    if (read != Read::kOk)
      return read;
    if (text_[pos_] != ':')
      return Read::kBad;
    ++pos_;
    read = Skip();
    if (read != Read::kOk)
      return read;
    gufo::ext::ScannedToolArgument argument;
    argument.name = std::move(key);
    if (text_[pos_] == '"') {
      read = String(&argument.value);
      argument.is_string = true;
      if (read == Read::kShort) {
        if (partial_ && unfinished != nullptr)
          *unfinished = std::move(argument);
        return Read::kShort;
      }
      if (read != Read::kOk)
        return read;
    } else {
      const std::size_t begin = pos_;
      std::size_t end = 0;
      read = Value(&end, 0);
      if (read != Read::kOk)
        return read;
      argument.value = Trimmed(begin, end);
      argument.is_string = false;
    }
    return Append(arguments, std::move(argument));
  }

  Read String(std::string* out) {
    if (text_[pos_] != '"')
      return Read::kBad;
    ++pos_;
    while (pos_ < text_.size()) {
      const unsigned char byte = static_cast<unsigned char>(text_[pos_]);
      if (byte == '"') {
        ++pos_;
        return Read::kOk;
      }
      if (byte < 0x20)
        return Read::kBad;
      if (byte != '\\') {
        if (out != nullptr)
          out->push_back(static_cast<char>(byte));
        ++pos_;
        continue;
      }
      const Read escape = Escape(out);
      if (escape != Read::kOk)
        return escape;
    }
    return Read::kShort;
  }

  Read Escape(std::string* out) {
    const std::size_t start = pos_;
    if (start + 1 >= text_.size())
      return Read::kShort;
    const char kind = text_[start + 1];
    if (kind == 'u')
      return Unicode(out);
    char decoded = 0;
    switch (kind) {
      case '"':
        decoded = '"';
        break;
      case '\\':
        decoded = '\\';
        break;
      case '/':
        decoded = '/';
        break;
      case 'b':
        decoded = '\b';
        break;
      case 'f':
        decoded = '\f';
        break;
      case 'n':
        decoded = '\n';
        break;
      case 'r':
        decoded = '\r';
        break;
      case 't':
        decoded = '\t';
        break;
      default:
        return Read::kBad;
    }
    if (out != nullptr)
      out->push_back(decoded);
    pos_ = start + 2;
    return Read::kOk;
  }

  Read Unicode(std::string* out) {
    const std::size_t start = pos_;
    std::uint32_t code = 0;
    Read read = ReadHex4(text_, start + 2, &code);
    if (read != Read::kOk)
      return read;
    std::size_t next = start + 6;
    if (code >= 0xD800 && code <= 0xDBFF) {
      if (next >= text_.size())
        return Read::kShort;
      if (text_[next] != '\\')
        return Read::kBad;
      if (next + 1 >= text_.size())
        return Read::kShort;
      if (text_[next + 1] != 'u')
        return Read::kBad;
      std::uint32_t low = 0;
      read = ReadHex4(text_, next + 2, &low);
      if (read != Read::kOk)
        return read;
      if (low < 0xDC00 || low > 0xDFFF)
        return Read::kBad;
      code = 0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00);
      next += 6;
    } else if (code >= 0xDC00 && code <= 0xDFFF) {
      return Read::kBad;
    }
    if (out != nullptr)
      AppendUtf8(out, code);
    pos_ = next;
    return Read::kOk;
  }

  Read Literal(std::string_view literal, std::size_t* end) {
    const std::string_view rest = text_.substr(pos_);
    const std::size_t length = std::min(rest.size(), literal.size());
    if (rest.substr(0, length) != literal.substr(0, length))
      return Read::kBad;
    if (rest.size() < literal.size())
      return Read::kShort;
    const std::size_t after = pos_ + literal.size();
    if (after == text_.size())
      return Read::kShort;
    const char next = text_[after];
    if (!IsSpace(next) && next != ',' && next != '}' && next != ']')
      return Read::kBad;
    pos_ = after;
    *end = after;
    return Read::kOk;
  }

  Read Number(std::size_t* end) {
    std::size_t at = pos_;
    if (at < text_.size() && text_[at] == '-')
      ++at;
    if (at >= text_.size())
      return Read::kShort;
    if (text_[at] == '0') {
      ++at;
    } else if (text_[at] >= '1' && text_[at] <= '9') {
      do {
        ++at;
      } while (at < text_.size() && text_[at] >= '0' && text_[at] <= '9');
    } else {
      return Read::kBad;
    }
    if (at >= text_.size())
      return Read::kShort;
    if (text_[at] == '.') {
      ++at;
      if (at >= text_.size())
        return Read::kShort;
      if (text_[at] < '0' || text_[at] > '9')
        return Read::kBad;
      do {
        ++at;
      } while (at < text_.size() && text_[at] >= '0' && text_[at] <= '9');
    }
    if (at >= text_.size())
      return Read::kShort;
    if (text_[at] == 'e' || text_[at] == 'E') {
      ++at;
      if (at < text_.size() && (text_[at] == '+' || text_[at] == '-'))
        ++at;
      if (at >= text_.size())
        return Read::kShort;
      if (text_[at] < '0' || text_[at] > '9')
        return Read::kBad;
      do {
        ++at;
      } while (at < text_.size() && text_[at] >= '0' && text_[at] <= '9');
    }
    if (at >= text_.size())
      return Read::kShort;
    const char next = text_[at];
    if (!IsSpace(next) && next != ',' && next != '}' && next != ']')
      return Read::kBad;
    pos_ = at;
    *end = at;
    return Read::kOk;
  }

  Read Value(std::size_t* end, int depth) {
    if (depth > kMaxDepth)
      return Read::kBad;
    Read read = Skip();
    if (read != Read::kOk)
      return read;
    const char first = text_[pos_];
    if (first == '"') {
      read = String(nullptr);
      if (read == Read::kOk)
        *end = pos_;
      return read;
    }
    if (first == '{' || first == '[')
      return Container(end, depth + 1);
    if (first == 't')
      return Literal("true", end);
    if (first == 'f')
      return Literal("false", end);
    if (first == 'n')
      return Literal("null", end);
    if (first == '-' || (first >= '0' && first <= '9'))
      return Number(end);
    return Read::kBad;
  }

  Read Container(std::size_t* end, int depth) {
    if (depth > kMaxDepth)
      return Read::kBad;
    const bool object = text_[pos_] == '{';
    const char close = object ? '}' : ']';
    ++pos_;
    Read read = Skip();
    if (read != Read::kOk)
      return read;
    if (text_[pos_] == close) {
      ++pos_;
      *end = pos_;
      return Read::kOk;
    }
    while (true) {
      if (object) {
        read = Skip();
        if (read != Read::kOk)
          return read;
        if (text_[pos_] != '"')
          return Read::kBad;
        read = String(nullptr);
        if (read != Read::kOk)
          return read;
        read = Skip();
        if (read != Read::kOk)
          return read;
        if (text_[pos_] != ':')
          return Read::kBad;
        ++pos_;
      }
      std::size_t ignored = 0;
      read = Value(&ignored, depth);
      if (read != Read::kOk)
        return read;
      read = Skip();
      if (read != Read::kOk)
        return read;
      if (text_[pos_] == close) {
        ++pos_;
        *end = pos_;
        return Read::kOk;
      }
      if (text_[pos_] != ',')
        return Read::kBad;
      ++pos_;
    }
  }

  std::string_view text_;
  std::size_t pos_;
  bool partial_;
};

struct MarkerHit {
  std::size_t begin{0};
  std::size_t length{0};
};

std::optional<MarkerHit> FindMarker(
    std::string_view text, std::span<const std::string_view> markers,
    std::size_t from) {
  std::optional<MarkerHit> best;
  for (const auto marker : markers) {
    if (marker.empty())
      continue;
    const std::size_t found = text.find(marker, from);
    if (found == std::string_view::npos)
      continue;
    if (!best || found < best->begin)
      best = MarkerHit{found, marker.size()};
  }
  return best;
}

bool ValidToolName(std::string_view name) {
  if (name.empty())
    return false;
  return name.find_first_of(" \t\r\n[") == std::string_view::npos;
}

}  // namespace

void ScanMistralToolCalls(
    std::string_view text, std::span<const std::string_view> markers,
    std::vector<gufo::ext::ScannedToolCall>* calls,
    std::vector<std::pair<std::size_t, std::size_t>>* spans, bool partial) {
  if (calls == nullptr)
    return;
  std::size_t cursor = 0;
  while (cursor < text.size()) {
    const auto hit = FindMarker(text, markers, cursor);
    if (!hit)
      return;
    const std::size_t name_begin = hit->begin + hit->length;
    const std::size_t args_at = text.find(kArgs, name_begin);
    if (args_at == std::string_view::npos)
      return;
    const std::string_view name = text.substr(name_begin, args_at - name_begin);
    if (!ValidToolName(name))
      return;
    gufo::ext::ScannedToolCall call;
    call.name = std::string(name);
    std::optional<gufo::ext::ScannedToolArgument> unfinished;
    JsonReader reader(text, args_at + kArgs.size(), partial);
    const Read read = reader.Arguments(&call.arguments, &unfinished);
    if (read == Read::kOk) {
      call.valid = true;
      call.complete = true;
      if (spans != nullptr)
        spans->emplace_back(hit->begin, reader.pos());
      calls->push_back(std::move(call));
      cursor = reader.pos();
      continue;
    }
    if (read == Read::kShort && partial) {
      call.valid = true;
      call.unfinished = std::move(unfinished);
      calls->push_back(std::move(call));
    }
    return;
  }
}

gufo::ext::ToolDialect MakeMistralToolDialect() {
  gufo::ext::ToolDialect dialect;
  dialect.id = "mistral";
  dialect.markers = {kMarker};
  dialect.reasoning_markers = {kMarker};
  dialect.scan_tool_calls = &ScanMistralToolCalls;
  auto& syntax = dialect.syntax.emplace();
  syntax.open = std::string(kMarker);
  syntax.name_suffix = std::string(kArgs);
  syntax.close = "";
  syntax.block_close = "";
  syntax.name_delimiters = "[";
  syntax.reasoning_header = true;
  return dialect;
}

}  // namespace nemochonk
