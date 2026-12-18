#include "../src/tool_dialect.hpp"

#include <gufo/ext/registry.hpp>
#include <gufo/ext/text.hpp>

#include <cstddef>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

void nemochonk_register(gufo::ext::Registry& registry);

namespace {

using gufo::ext::ScannedToolArgument;
using gufo::ext::ScannedToolCall;

void Expect(bool condition, std::string_view message) {
  if (!condition)
    throw std::runtime_error("tool dialect: " + std::string(message));
}

const std::vector<std::string_view> kMarkers{"[TOOL_CALLS]"};

void TestDialectAndRegistration() {
  std::cout << "checking Mistral dialect metadata\n";
  const auto dialect = nemochonk::MakeMistralToolDialect();
  Expect(dialect.id == "mistral", "id");
  Expect(dialect.markers.size() == 1 && dialect.markers.front() == "[TOOL_CALLS]",
         "markers");
  Expect(dialect.reasoning_markers.size() == 1 &&
             dialect.reasoning_markers.front() == "[TOOL_CALLS]",
         "reasoning markers");
  Expect(dialect.closers.empty(), "closers");
  Expect(dialect.scan_tool_calls == &nemochonk::ScanMistralToolCalls, "scanner");
  Expect(dialect.syntax.has_value(), "syntax");
  const auto& syntax = *dialect.syntax;
  Expect(syntax.open == "[TOOL_CALLS]", "syntax open");
  Expect(syntax.name_prefix.empty(), "name prefix");
  Expect(syntax.name_suffix == "[ARGS]", "name suffix");
  Expect(syntax.close.empty(), "empty close");
  Expect(syntax.block_close.empty(), "empty block close");
  Expect(syntax.call_separator.empty(), "call separator");
  Expect(syntax.repeat_prefix.empty() && syntax.repeat_suffix.empty(), "repeat");
  Expect(syntax.name_delimiters == "[", "name delimiters");
  Expect(syntax.values.string_open.empty() && syntax.values.string_close.empty(),
         "JSON string values");
  Expect(syntax.values.bare_keys == false, "quoted keys");
  Expect(syntax.values.whitespace == true, "spaced JSON values");
  Expect(syntax.values.sorted_keys == false, "schema key order");
  Expect(!syntax.tagged.has_value(), "untagged JSON arguments");
  Expect(syntax.reasoning_header, "reasoning call header");
  gufo::ext::Registry registry;
  nemochonk_register(registry);
  const auto* registered = gufo::ext::FindToolDialect("mistral");
  Expect(registered != nullptr, "registered dialect lookup");
  Expect(registered->markers == dialect.markers &&
             registered->syntax == dialect.syntax,
         "registered dialect matches");
  std::cout << "PASS dialect metadata and registration\n";
}

void TestCompleteAndMultipleCalls() {
  std::cout << "checking complete and multiple tool calls\n";
  const std::string text =
      "[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\", \"days\": 3}"
      "[TOOL_CALLS]get_time[ARGS]{\"zone\": \"UTC\", \"flags\": [true, null, -1.5e2]}";
  std::vector<ScannedToolCall> calls;
  std::vector<std::pair<std::size_t, std::size_t>> spans;
  nemochonk::ScanMistralToolCalls(text, kMarkers, &calls, &spans, false);
  Expect(calls.size() == 2 && spans.size() == 2, "two complete calls");
  Expect(calls[0].name == "get_weather" && calls[0].valid && calls[0].complete,
         "first call state");
  Expect(calls[0].arguments.size() == 2, "first call argument count");
  Expect(calls[0].arguments[0].name == "city" &&
             calls[0].arguments[0].value == "Paris" &&
             calls[0].arguments[0].is_string,
         "string argument");
  Expect(calls[0].arguments[1].name == "days" &&
             calls[0].arguments[1].value == "3" &&
             !calls[0].arguments[1].is_string,
         "number argument");
  Expect(calls[1].name == "get_time" && calls[1].valid && calls[1].complete,
         "second call state");
  Expect(calls[1].arguments.size() == 2, "second call argument count");
  Expect(calls[1].arguments[1].name == "flags" &&
             calls[1].arguments[1].value == "[true, null, -1.5e2]" &&
             !calls[1].arguments[1].is_string,
         "JSON array argument");
  Expect(spans[0].first == 0 && spans[0].second == spans[1].first,
         "first span");
  const std::string first = "[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\", \"days\": 3}";
  Expect(spans[0].second == first.size(), "first span range");
  Expect(spans[1].second == text.size(), "second span range");
  Expect(calls[0].unfinished == std::nullopt, "no unfinished argument");
  std::cout << "PASS complete and multiple tool calls\n";
}

void TestStringsAndNestedValues() {
  std::cout << "checking escaped strings and nested JSON values\n";
  const std::string text =
      "[TOOL_CALLS]echo[ARGS]{\"text\": \"a\\\"b\\n\\u00e9\\ud83d\\ude00\", "
      "\"obj\": {\"k\": [true, null]}, \"empty\": {}}";
  std::vector<ScannedToolCall> calls;
  std::vector<std::pair<std::size_t, std::size_t>> spans;
  nemochonk::ScanMistralToolCalls(text, kMarkers, &calls, &spans, false);
  Expect(calls.size() == 1 && calls[0].complete && spans.size() == 1,
         "nested call complete");
  Expect(calls[0].arguments.size() == 3, "nested argument count");
  Expect(calls[0].arguments[0].value == "a\"b\n\xC3\xA9\xF0\x9F\x98\x80" &&
             calls[0].arguments[0].is_string,
         "decoded escaped string");
  Expect(calls[0].arguments[1].name == "obj" &&
             calls[0].arguments[1].value == "{\"k\": [true, null]}" &&
             !calls[0].arguments[1].is_string,
         "nested object text");
  Expect(calls[0].arguments[2].name == "empty" &&
             calls[0].arguments[2].value == "{}" &&
             !calls[0].arguments[2].is_string,
         "empty object text");
  std::vector<ScannedToolCall> no_calls;
  std::vector<std::pair<std::size_t, std::size_t>> no_spans;
  nemochonk::ScanMistralToolCalls("[TOOL_CALLS]echo[ARGS]{\"city\": }", kMarkers,
                                  &no_calls, &no_spans, false);
  Expect(no_calls.empty() && no_spans.empty(), "malformed call rejected");
  nemochonk::ScanMistralToolCalls("[TOOL_CALLS]echo[ARGS]{\"x\": 1, \"x\": 2}",
                                  kMarkers, &no_calls, &no_spans, false);
  Expect(no_calls.empty(), "conflicting duplicate rejected");
  std::cout << "PASS escaped strings and nested JSON values\n";
}

void TestPartialCalls() {
  std::cout << "checking partial tool calls\n";
  const std::string prefix =
      "[TOOL_CALLS]get_weather[ARGS]{\"days\": 3, \"city\": \"Par";
  std::vector<ScannedToolCall> short_calls;
  std::vector<std::pair<std::size_t, std::size_t>> spans;
  nemochonk::ScanMistralToolCalls(prefix, kMarkers, &short_calls, &spans, true);
  Expect(spans.empty() && short_calls.size() == 1, "one partial call");
  const auto& first = short_calls[0];
  Expect(first.name == "get_weather" && first.valid && !first.complete,
         "partial call state");
  Expect(first.arguments.size() == 1 && first.arguments[0].name == "days" &&
             first.arguments[0].value == "3" && !first.arguments[0].is_string,
         "closed partial argument");
  Expect(first.unfinished.has_value() &&
             first.unfinished->name == "city" &&
             first.unfinished->value == "Par" &&
             first.unfinished->is_string,
         "unfinished string argument");
  const std::string longer = prefix + "is\"}";
  std::vector<ScannedToolCall> full_calls;
  nemochonk::ScanMistralToolCalls(longer, kMarkers, &full_calls, &spans, false);
  Expect(full_calls.size() == 1 && full_calls[0].complete &&
             full_calls[0].arguments.size() == 2 &&
             full_calls[0].arguments[1].value == "Paris",
         "growing partial argument completes");
  std::vector<ScannedToolCall> partial_no_string;
  nemochonk::ScanMistralToolCalls(
      "[TOOL_CALLS]get_weather[ARGS]{\"days\": 3", kMarkers,
      &partial_no_string, &spans, true);
  Expect(partial_no_string.size() == 1 &&
             !partial_no_string[0].unfinished.has_value() &&
             partial_no_string[0].arguments.empty(),
         "partial without open string");
  std::vector<ScannedToolCall> partial_name;
  nemochonk::ScanMistralToolCalls("[TOOL_CALLS]get_wea", kMarkers,
                                  &partial_name, &spans, true);
  Expect(partial_name.empty(), "name incomplete");
  std::vector<ScannedToolCall> malformed_partial;
  nemochonk::ScanMistralToolCalls("[TOOL_CALLS]get_weather[ARGS]{\"days\": x",
                                  kMarkers, &malformed_partial, &spans, true);
  Expect(malformed_partial.empty(), "malformed partial rejected");
  std::cout << "PASS partial tool calls\n";
}

void TestProseAndMissingArgs() {
  std::cout << "checking prose and malformed prose markers\n";
  std::vector<ScannedToolCall> calls;
  std::vector<std::pair<std::size_t, std::size_t>> spans;
  nemochonk::ScanMistralToolCalls("Plain prose without any tool marker.",
                                  kMarkers, &calls, &spans, false);
  Expect(calls.empty() && spans.empty(), "plain prose");
  nemochonk::ScanMistralToolCalls("The marker [TOOL_CALLS] is documented.",
                                  kMarkers, &calls, &spans, false);
  Expect(calls.empty() && spans.empty(), "marker mention without arguments");
  nemochonk::ScanMistralToolCalls(
      "Before [TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\"} after",
      kMarkers, &calls, &spans, false);
  Expect(calls.size() == 1 && spans.size() == 1, "prose around a call");
  Expect(spans[0].first == 7 && spans[0].second ==
             std::string_view("Before [TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\"}").size(),
         "span excludes surrounding prose");
  std::cout << "PASS prose and malformed prose markers\n";
}

}  // namespace

int main() {
  try {
    TestDialectAndRegistration();
    TestCompleteAndMultipleCalls();
    TestStringsAndNestedValues();
    TestPartialCalls();
    TestProseAndMissingArgs();
  } catch (const std::exception& error) {
    std::cerr << "FAIL " << error.what() << "\n";
    return 1;
  }
  std::cout << "All Mistral tool dialect tests passed\n";
  return 0;
}
