#include "../src/chat_template.hpp"
#include "../src/tokenizer.hpp"

#include <gufo/ext/json.hpp>

#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using gufo::ext::ChatMessage;
using gufo::ext::ChatRequest;
using gufo::ext::ChatRole;
using gufo::ext::ChatTool;
using gufo::json::Value;

std::vector<Value> ExpectedTokens(const Value& fixture) {
  const Value* tokens = fixture.find("tokens");
  if (tokens == nullptr || !tokens->is_array())
    throw std::runtime_error("fixture has no token array");
  return tokens->items();
}

std::string ExpectedText(const Value& fixture) {
  const Value* text = fixture.find("text");
  if (text == nullptr || !text->is_string())
    throw std::runtime_error("fixture has no text");
  return text->str();
}

ChatRequest SingleUser() {
  ChatRequest request;
  request.messages.push_back(ChatMessage(ChatRole::kUser, "Hello"));
  return request;
}

ChatRequest SystemUser() {
  ChatRequest request;
  request.messages.push_back(
      ChatMessage(ChatRole::kSystem, "You are helpful."));
  request.messages.push_back(ChatMessage(ChatRole::kUser, "Hi"));
  return request;
}

ChatRequest DeveloperSystemUser() {
  ChatRequest request;
  request.messages.push_back(
      ChatMessage(ChatRole::kDeveloper, "You are helpful."));
  request.messages.push_back(ChatMessage(ChatRole::kUser, "Hi"));
  return request;
}

ChatRequest MultiTurn() {
  ChatRequest request;
  request.messages.push_back(ChatMessage(ChatRole::kUser, "Hello"));
  request.messages.push_back(ChatMessage(ChatRole::kAssistant, "Hi there!"));
  request.messages.push_back(ChatMessage(ChatRole::kUser, "How are you?"));
  return request;
}

ChatRequest ThinkingHistory() {
  ChatRequest request;
  request.messages.push_back(
      ChatMessage(ChatRole::kUser, "What is 2+2?"));
  request.messages.push_back(ChatMessage(ChatRole::kAssistant,
                                          "The answer is 4.", "", "2+2=4"));
  request.messages.push_back(ChatMessage(ChatRole::kUser, "Thanks"));
  return request;
}

ChatRequest ToolsCallResult() {
  ChatRequest request;
  ChatTool tool;
  tool.name = "get_weather";
  tool.description = "Gets the current weather in a city.";
  tool.parameters_json =
      "{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\","
      "\"description\":\"The city name\"}},\"required\":[\"city\"]}";
  request.tools.push_back(tool);
  request.messages.push_back(
      ChatMessage(ChatRole::kUser, "Weather in Paris?"));
  ChatMessage call(ChatRole::kAssistant, "");
  ChatMessage::ToolCall function_call;
  function_call.id = "123456789";
  function_call.name = "get_weather";
  function_call.arguments.push_back(
      {.name = "city", .value = "Paris", .is_string = true});
  call.tool_calls.push_back(std::move(function_call));
  request.messages.push_back(call);
  ChatMessage result(ChatRole::kTool, "{\"temperature\": 20, \"unit\": \"celsius\"}");
  result.tool_call_id = "123456789";
  result.name = "get_weather";
  request.messages.push_back(result);
  request.messages.push_back(ChatMessage(ChatRole::kUser, "Thanks"));
  return request;
}

void Check(const nemochonk::TekkenTokenizer& tokenizer,
           const std::string& name, const ChatRequest& request,
           const Value& fixture) {
  const auto rendered =
      nemochonk::chat_template::RenderAndTokenize(tokenizer, request);
  if (!rendered) throw std::runtime_error(name + ": render returned nullopt");
  const auto expected = ExpectedTokens(fixture);
  if (rendered->size() != expected.size()) {
    throw std::runtime_error(name + ": token count mismatch: got " +
                             std::to_string(rendered->size()) + " expected " +
                             std::to_string(expected.size()));
  }
  for (std::size_t i = 0; i < rendered->size(); ++i) {
    const auto want = static_cast<nemochonk::TokenId>(expected[i].as_size());
    if ((*rendered)[i] != want) {
      throw std::runtime_error(name + ": token mismatch at " +
                               std::to_string(i) + ": got " +
                               std::to_string((*rendered)[i]) + " expected " +
                               std::to_string(want));
    }
  }
  const auto text = tokenizer.Decode(*rendered);
  const auto want_text = ExpectedText(fixture);
  if (text != want_text) {
    throw std::runtime_error(name + ": text mismatch: got [" + text +
                             "] expected [" + want_text + "]");
  }
  std::cout << "PASS " << name << " tokens=" << rendered->size() << "\n";
}

void CheckReasoningMetadata(const nemochonk::TekkenTokenizer& tokenizer) {
  const auto open = nemochonk::chat_template::ReasoningOpen();
  const auto close = nemochonk::chat_template::ReasoningClose();
  const auto open_id = tokenizer.FindSpecial(open);
  const auto close_id = tokenizer.FindSpecial(close);
  if (!open_id || !close_id)
    throw std::runtime_error("reasoning delimiters are not special tokens");
  if (*open_id != 34 || *close_id != 35)
    throw std::runtime_error("unexpected reasoning token IDs");
  const ChatRequest request = SingleUser();
  if (nemochonk::chat_template::InitialOutputState(request) !=
      gufo::ext::InitialOutputState::kAuto)
    throw std::runtime_error("unexpected initial output state");
  const auto markup = nemochonk::chat_template::ReasoningDelimiters();
  if (markup.open != open || markup.close != close || !markup.repeats)
    throw std::runtime_error("unexpected reasoning markup metadata");
  const auto tags = nemochonk::chat_template::ReasoningBudgetTags();
  if (tags.start != open || tags.forced_end != close || tags.ends.size() != 1 ||
      tags.ends.front() != close)
    throw std::runtime_error("unexpected reasoning budget tags");
  const ChatRequest thinking = ThinkingHistory();
  const auto rendered =
      nemochonk::chat_template::RenderAndTokenize(tokenizer, thinking);
  if (!rendered) throw std::runtime_error("thinking history render failed");
  bool saw_open = false;
  bool saw_close = false;
  for (const auto id : *rendered) {
    if (id == *open_id) saw_open = true;
    if (id == *close_id) saw_close = true;
  }
  if (!saw_open || !saw_close)
    throw std::runtime_error("thinking history lost reasoning delimiters");
  for (const auto& message : thinking.messages) {
    if (message.content.find("[THINK]") != std::string::npos ||
        message.content.find("[/THINK]") != std::string::npos)
      throw std::runtime_error("assistant content leaked reasoning markup");
  }
  ChatRequest literal = SingleUser();
  literal.messages[0].content = "A [THINK] B [/THINK] C";
  const auto literal_tokens =
      nemochonk::chat_template::RenderAndTokenize(tokenizer, literal);
  if (!literal_tokens) throw std::runtime_error("literal render failed");
  for (const auto id : *literal_tokens) {
    if (id == *open_id || id == *close_id)
      throw std::runtime_error("content text was tokenized as reasoning markup");
  }
  if (tokenizer.Decode(*literal_tokens) !=
      "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS]"
      "[INST]A [THINK] B [/THINK] C[/INST]")
    throw std::runtime_error("literal markup content did not round-trip");
  std::cout << "PASS reasoning_metadata open=" << *open_id
            << " close=" << *close_id
            << " initial=kAuto delimiters=" << open << "|" << close << "\n";
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 3) {
    std::cerr << "usage: chat_template_test <tekken.json> <fixtures.json>\n";
    return 2;
  }
  std::string error;
  const auto tokenizer = nemochonk::TekkenTokenizer::Load(argv[1], &error);
  if (!tokenizer) {
    std::cerr << error << "\n";
    return 1;
  }
  std::ifstream input(argv[2], std::ios::binary);
  if (!input) {
    std::cerr << "cannot open fixtures " << argv[2] << "\n";
    return 1;
  }
  std::ostringstream buffer;
  buffer << input.rdbuf();
  const Value fixtures = gufo::json::parse(buffer.str());
  if (!fixtures.is_object()) {
    std::cerr << "fixtures must be an object\n";
    return 1;
  }
  try {
    Check(*tokenizer, "single_user", SingleUser(), *fixtures.find("single_user"));
    Check(*tokenizer, "system_user", SystemUser(), *fixtures.find("system_user"));
    Check(*tokenizer, "developer_system_user", DeveloperSystemUser(),
          *fixtures.find("system_user"));
    Check(*tokenizer, "multi_turn", MultiTurn(), *fixtures.find("multi_turn"));
    Check(*tokenizer, "thinking_history", ThinkingHistory(),
          *fixtures.find("thinking_history"));
    Check(*tokenizer, "tools_call_result", ToolsCallResult(),
          *fixtures.find("tools_call_result"));
    ChatRequest low = SingleUser();
    low.reasoning.effort = gufo::ReasoningEffort::kLow;
    Check(*tokenizer, "effort_low", low, *fixtures.find("effort_low"));
    ChatRequest high = SingleUser();
    high.reasoning.effort = gufo::ReasoningEffort::kHigh;
    Check(*tokenizer, "effort_high", high, *fixtures.find("effort_high"));
    ChatRequest max = SingleUser();
    max.reasoning.effort = gufo::ReasoningEffort::kMax;
    Check(*tokenizer, "effort_max", max, *fixtures.find("effort_max"));
    CheckReasoningMetadata(*tokenizer);
  } catch (const std::exception& failure) {
    std::cerr << "FAIL " << failure.what() << "\n";
    return 1;
  }
  return 0;
}
