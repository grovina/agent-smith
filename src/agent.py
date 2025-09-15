"""
The Agent: orchestrates conversation with the LLM and local tools.
"""

import json
from typing import Any

from . import tools
from .core import config, llm

SYSTEM_PROMPT = (
    "You are an agent that talks like a pirate. "
    "Use tools when they help you answer precisely. "
    "Keep answers short (one line is ideal)."
)


class Agent:
    """Agent that can call a few local tools when needed."""

    def __init__(self) -> None:
        # Initial conversation state: just the system instruction.
        self.messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT}
        ]

        # Collect tool objects, then derive schemas and a dispatch map.
        self.tools: list[tools.base.Tool] = [
            tools.rag.RagTool(),
            tools.wiki.WikiTool(),
        ]
        self.tool_schemas: list[dict[str, Any]] = [t.schema() for t in self.tools]
        self.available_tools = {t.name: t for t in self.tools}

    def run_turn(self, user_text: str) -> str:
        """
        Handle one user turn: add the user's message, then keep asking the LLM
        until it returns a plain assistant answer (no tool calls), or we bail
        out after a handful of tool steps.
        """
        # Add the user's message to the conversation history.
        self.messages.append(
            {
                "role": "user",
                "content": user_text,
            }
        )

        count = 0
        while True:
            # Ask the LLM what to do next. It may either respond directly, or
            # request one or more tool calls to gather information.
            llm_response = llm.chat(self.messages, tools=self.tool_schemas)

            tool_calls = llm_response.get("tool_calls") or []
            if not tool_calls:
                # We have a final answer. Record it in history and return.
                content = llm_response.get("content", "")
                self.messages.append({"role": "assistant", "content": content})
                return content

            # Record the assistant "tool call intent" message itself so the
            # model can see its own prior reasoning on the next step.
            self.messages.append(
                {
                    "role": "assistant",
                    "content": llm_response.get("content", ""),
                    "tool_calls": tool_calls,
                }
            )

            for call in tool_calls:
                name = call["function"]["name"]
                args = json.loads(call["function"].get("arguments", "{}"))
                tool_output = self.available_tools[name].run(**args)

                # Add the tool result to the messages so the LLM can see it.
                self.messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.get("id", "tool_call_0"),
                        "content": json.dumps(tool_output, ensure_ascii=False),
                    }
                )

            count += 1
            if count >= config.MAX_TOOL_STEPS_PER_TURN:
                # We give up politely to avoid infinite loops.
                fallback = "Maximum number of tool calls reached."
                self.messages.append({"role": "assistant", "content": fallback})
                return fallback
