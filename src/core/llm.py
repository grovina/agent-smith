"""
Tiny OpenAI client wrapper used by the agent and tools.

We expose two very small functions:
- chat(messages, tools=None): ask the chat model, optionally with tool/function-calling
- embed(texts): get real embeddings for RAG

We keep the return values simple and Pythonic for readability in class.
"""

from typing import Any

from openai import OpenAI

from . import config

_client = OpenAI(api_key=config.OPENAI_API_KEY)


def chat(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    params: dict[str, Any] = {
        "model": config.CHAT_MODEL,
        "messages": messages,
    }
    if tools:
        params["tools"] = tools

    response = _client.chat.completions.create(**params)
    message = response.choices[0].message

    result: dict[str, Any] = {
        "role": message.role,
        "content": message.content or "",
        "tool_calls": [],
    }
    if message.tool_calls:
        for call in message.tool_calls:
            result["tool_calls"].append(
                {
                    "id": call.id,
                    "type": call.type,
                    "function": {
                        "name": call.function.name,
                        "arguments": call.function.arguments,
                    },
                }
            )
    return result
