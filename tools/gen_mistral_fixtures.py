#!/usr/bin/env python3
"""Generate reference NemoChonk/Mistral v15 token fixtures with mistral_common."""
import json
import sys
from mistral_common.protocol.instruct.messages import (
    AssistantMessage, SystemMessage, TextChunk, ThinkChunk, ToolMessage, UserMessage)
from mistral_common.protocol.instruct.request import ChatCompletionRequest, ReasoningEffort
from mistral_common.protocol.instruct.tool_calls import Function, FunctionCall, Tool, ToolCall
from mistral_common.tokens.tokenizers.base import SpecialTokenPolicy
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

path = sys.argv[1]
tok = MistralTokenizer.from_file(path)
weather = Tool(function=Function(
    name="get_weather", description="Gets the current weather in a city.",
    parameters={"type": "object", "properties": {"city": {"type": "string", "description": "The city name"}}, "required": ["city"]}))

def build(messages, tools=None, effort=None):
    req = ChatCompletionRequest(messages=messages, tools=tools, reasoning_effort=effort)
    out = tok.encode_chat_completion(req)
    return {"tokens": out.tokens, "text": tok.decode(out.tokens, special_token_policy=SpecialTokenPolicy.KEEP)}

cases = {
    "single_user": build([UserMessage(content="Hello")]),
    "system_user": build([SystemMessage(content="You are helpful."), UserMessage(content="Hi")]),
    "multi_turn": build([UserMessage(content="Hello"), AssistantMessage(content="Hi there!"), UserMessage(content="How are you?")]),
    "thinking_history": build([UserMessage(content="What is 2+2?"),
        AssistantMessage(content=[ThinkChunk(thinking="2+2=4", closed=True), TextChunk(text="The answer is 4.")]),
        UserMessage(content="Thanks")]),
    "tools_call_result": build([
        UserMessage(content="Weather in Paris?"),
        AssistantMessage(content="", tool_calls=[ToolCall(id="123456789", function=FunctionCall(name="get_weather", arguments={"city": "Paris"}))]),
        ToolMessage(content='{"temperature": 20, "unit": "celsius"}', tool_call_id="123456789", name="get_weather"),
        UserMessage(content="Thanks")], tools=[weather]),
    "effort_low": build([UserMessage(content="Hello")], effort=ReasoningEffort.low),
    "effort_high": build([UserMessage(content="Hello")], effort=ReasoningEffort.high),
    "effort_max": build([UserMessage(content="Hello")], effort=ReasoningEffort.max),
}
print(json.dumps(cases, indent=2, ensure_ascii=False))
