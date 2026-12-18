#include "chat_template.hpp"

#include <gufo/ext/json.hpp>

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace nemochonk::chat_template {
namespace {

using gufo::ext::ChatMessage;
using gufo::ext::ChatRequest;
using gufo::ext::ChatRole;
using gufo::ext::ChatTool;
using gufo::json::Value;

void EmitSpecial(std::vector<Piece>* out, std::string token) {
  out->push_back({.kind = PieceKind::kSpecial, .text = std::move(token)});
}

void EmitText(std::vector<Piece>* out, std::string text) {
  if (text.empty()) return;
  out->push_back({.kind = PieceKind::kText, .text = std::move(text)});
}

void EmitContent(std::vector<Piece>* out, std::size_t message_index,
                 const ChatMessage& message) {
  out->push_back({.kind = PieceKind::kContent,
                  .text = {},
                  .message_index = message_index,
                  .begin = 0,
                  .end = message.content.size()});
}

bool IsToolDefinitionSection(const ChatRequest& request) {
  return !request.tools.empty();
}

std::string RenderToolCallArguments(
    const std::vector<ChatMessage::ToolArgument>& arguments) {
  Value object = Value::object();
  for (const auto& argument : arguments) {
    if (argument.is_string) {
      object[argument.name] = argument.value;
    } else {
      try {
        object[argument.name] = gufo::json::parse(argument.value);
      } catch (const std::exception&) {
        object[argument.name] = argument.value;
      }
    }
  }
  return object.tojson();
}

Value BuildToolDefinition(const ChatTool& tool) {
  Value parsed;
  bool have_parsed = false;
  if (!tool.definition_json.empty()) {
    try {
      parsed = gufo::json::parse(tool.definition_json);
      have_parsed = parsed.is_object();
    } catch (const std::exception&) {
      have_parsed = false;
    }
  }
  const Value* function = nullptr;
  if (have_parsed) {
    function = parsed.find("function");
    if (function != nullptr && !function->is_object()) function = nullptr;
  }
  const Value* source = function != nullptr ? function : nullptr;
  if (source == nullptr && have_parsed && parsed.find("name") != nullptr)
    source = &parsed;
  Value built_function = Value::object();
  if (source != nullptr) {
    if (const Value* name = source->find("name")) built_function["name"] = *name;
    if (const Value* description = source->find("description"))
      built_function["description"] = *description;
    else
      built_function["description"] = "";
    if (const Value* parameters = source->find("parameters"))
      built_function["parameters"] = *parameters;
    else
      built_function["parameters"] = Value::object();
  } else {
    built_function["name"] = tool.name;
    built_function["description"] = tool.description;
    Value parameters = Value::object();
    if (!tool.parameters_json.empty()) {
      try {
        parameters = gufo::json::parse(tool.parameters_json);
      } catch (const std::exception&) {
        parameters = Value::object();
      }
    }
    built_function["parameters"] = std::move(parameters);
  }
  Value result = Value::object();
  if (have_parsed) {
    if (const Value* type = parsed.find("type")) {
      result["type"] = *type;
    } else {
      result["type"] = "function";
    }
  } else {
    result["type"] = "function";
  }
  result["function"] = std::move(built_function);
  return result;
}

std::string RenderTools(const std::vector<ChatTool>& tools) {
  Value array = Value::array();
  for (const auto& tool : tools) array.push_back(BuildToolDefinition(tool));
  return array.tojson();
}

std::string RenderModelSettings(const ChatRequest& request) {
  Value settings = Value::object();
  settings["reasoning_effort"] = std::string(ReasoningEffortName(request));
  return settings.tojson();
}

struct PendingText {
  std::size_t message_index{0};
  std::size_t begin{0};
  std::size_t end{0};
};

void EmitPendingText(const ChatRequest& request,
                     std::vector<PendingText>* pending,
                     std::vector<Piece>* out) {
  for (std::size_t i = 0; i < pending->size(); ++i) {
    const auto& segment = (*pending)[i];
    if (i > 0 && segment.message_index != (*pending)[i - 1].message_index)
      EmitText(out, "\n\n");
    const auto& content = request.messages[segment.message_index].content;
    const auto begin = std::min(segment.begin, content.size());
    const auto end = std::min(segment.end, content.size());
    if (end <= begin) continue;
    out->push_back({.kind = PieceKind::kContent,
                    .text = {},
                    .message_index = segment.message_index,
                    .begin = begin,
                    .end = end});
  }
  pending->clear();
}

void EmitThink(std::vector<Piece>* out, std::string_view thought) {
  EmitSpecial(out, "[THINK]");
  EmitText(out, std::string(thought));
  EmitSpecial(out, "[/THINK]");
}

void RenderAssistantParts(const ChatRequest& request, std::size_t index,
                          std::vector<PendingText>* pending,
                          std::vector<Piece>* out) {
  const auto& message = request.messages[index];
  bool has_thought_part = false;
  for (const auto& part : message.parts) {
    if (part.thought) has_thought_part = true;
  }
  if (!has_thought_part && !message.thought.empty()) {
    EmitPendingText(request, pending, out);
    EmitThink(out, message.thought);
  }
  std::size_t content_cursor = 0;
  std::size_t thought_cursor = 0;
  for (const auto& part : message.parts) {
    if (part.thought) {
      const auto end = std::min(part.end, message.thought.size());
      if (end < thought_cursor) continue;
      EmitPendingText(request, pending, out);
      EmitThink(out, std::string_view(message.thought)
                          .substr(thought_cursor, end - thought_cursor));
      thought_cursor = end;
      continue;
    }
    const auto end = std::min(part.end, message.content.size());
    if (end > content_cursor)
      pending->push_back({index, content_cursor, end});
    if (end >= content_cursor) content_cursor = end;
  }
  if (content_cursor < message.content.size())
    pending->push_back({index, content_cursor, message.content.size()});
  if (has_thought_part && thought_cursor < message.thought.size()) {
    EmitPendingText(request, pending, out);
    EmitThink(out, std::string_view(message.thought).substr(thought_cursor));
  }
}

void RenderAssistantGroup(const ChatRequest& request,
                          const std::vector<std::size_t>& indices,
                          std::vector<Piece>* out) {
  std::vector<PendingText> pending;
  for (const auto index : indices) {
    const auto& message = request.messages[index];
    if (!message.parts.empty()) {
      RenderAssistantParts(request, index, &pending, out);
      continue;
    }
    if (!message.thought.empty()) {
      EmitPendingText(request, &pending, out);
      EmitThink(out, message.thought);
    }
    if (!message.content.empty())
      pending.push_back({index, 0, message.content.size()});
  }
  EmitPendingText(request, &pending, out);
  for (const auto index : indices) {
    const auto& message = request.messages[index];
    for (const auto& call : message.tool_calls) {
      EmitSpecial(out, "[TOOL_CALLS]");
      EmitText(out, call.name);
      EmitSpecial(out, "[ARGS]");
      EmitText(out, RenderToolCallArguments(call.arguments));
    }
  }
  EmitSpecial(out, "</s>");
}

}  // namespace

gufo::ext::InitialOutputState InitialOutputState(const ChatRequest&) {
  return gufo::ext::InitialOutputState::kAuto;
}

gufo::ext::ReasoningMarkup ReasoningDelimiters() {
  return {std::string(ReasoningOpen()), std::string(ReasoningClose()), true};
}

gufo::ext::ReasoningTags ReasoningBudgetTags() {
  return {ReasoningOpen(), ReasoningClose(), {ReasoningClose()}};
}

std::string_view ReasoningEffortName(const ChatRequest& request) {
  if (!request.reasoning.effort.has_value()) return "high";
  switch (*request.reasoning.effort) {
    case gufo::ReasoningEffort::kMinimal:
    case gufo::ReasoningEffort::kLow:
      return "low";
    case gufo::ReasoningEffort::kMedium:
    case gufo::ReasoningEffort::kHigh:
    case gufo::ReasoningEffort::kXHigh:
      return "high";
    case gufo::ReasoningEffort::kMax:
      return "max";
  }
  return "high";
}

bool Render(const ChatRequest& request, std::vector<Piece>* pieces,
            std::string* error) {
  if (pieces == nullptr) {
    if (error != nullptr) *error = "pieces output is null";
    return false;
  }
  if (request.messages.empty()) {
    if (error != nullptr) *error = "chat request has no messages";
    return false;
  }
  pieces->clear();
  EmitSpecial(pieces, "<s>");
  bool emitted_tools_and_settings = false;
  std::size_t index = 0;
  while (index < request.messages.size()) {
    const auto& first = request.messages[index];
    const bool assistant = first.role == ChatRole::kAssistant;
    const bool user = first.role == ChatRole::kUser;
    if (assistant || user) {
      std::vector<std::size_t> group;
      while (index < request.messages.size() &&
             request.messages[index].role == first.role) {
        group.push_back(index);
        ++index;
      }
      if (user) {
        if (!emitted_tools_and_settings) {
          if (IsToolDefinitionSection(request)) {
            EmitSpecial(pieces, "[AVAILABLE_TOOLS]");
            EmitText(pieces, RenderTools(request.tools));
            EmitSpecial(pieces, "[/AVAILABLE_TOOLS]");
          }
          EmitSpecial(pieces, "[MODEL_SETTINGS]");
          EmitText(pieces, RenderModelSettings(request));
          EmitSpecial(pieces, "[/MODEL_SETTINGS]");
          emitted_tools_and_settings = true;
        }
        EmitSpecial(pieces, "[INST]");
        bool first_part = true;
        for (const auto member : group) {
          if (!first_part) EmitText(pieces, "\n\n");
          EmitContent(pieces, member, request.messages[member]);
          first_part = false;
        }
        EmitSpecial(pieces, "[/INST]");
      } else {
        RenderAssistantGroup(request, group, pieces);
      }
      continue;
    }
    if (first.role == ChatRole::kSystem || first.role == ChatRole::kDeveloper) {
      EmitSpecial(pieces, "[SYSTEM_PROMPT]");
      EmitContent(pieces, index, first);
      EmitSpecial(pieces, "[/SYSTEM_PROMPT]");
    } else if (first.role == ChatRole::kTool) {
      EmitSpecial(pieces, "[TOOL_RESULTS]");
      EmitContent(pieces, index, first);
      EmitSpecial(pieces, "[/TOOL_RESULTS]");
    } else {
      if (error != nullptr) *error = "unsupported chat message role";
      return false;
    }
    ++index;
  }
  return true;
}

TokenId RequireSpecial(const TekkenTokenizer& tokenizer,
                       std::string_view token) {
  const auto id = tokenizer.FindSpecial(token);
  if (!id.has_value()) {
    throw std::runtime_error("missing special token: " + std::string(token));
  }
  return *id;
}

std::optional<std::vector<TokenId>> RenderAndTokenize(
    const TekkenTokenizer& tokenizer, const ChatRequest& request) {
  std::vector<Piece> pieces;
  if (!Render(request, &pieces, nullptr)) return std::nullopt;
  std::vector<TokenId> tokens;
  for (const auto& piece : pieces) {
    if (piece.kind == PieceKind::kSpecial) {
      tokens.push_back(RequireSpecial(tokenizer, piece.text));
    } else if (piece.kind == PieceKind::kText) {
      tokenizer.EncodeOrdinary(piece.text, &tokens);
    } else {
      const auto& content = request.messages[piece.message_index].content;
      const auto begin = std::min(piece.begin, content.size());
      const auto end = std::min(piece.end, content.size());
      tokenizer.EncodeOrdinary(
          std::string_view(content).substr(begin, end - begin), &tokens);
    }
  }
  return tokens;
}

}  // namespace nemochonk::chat_template
