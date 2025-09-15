"""
Wikipedia lookup tool (no API key required).

We call the public REST Summary API to get a concise description and URL.
This gives students a small but exciting "live web" integration while staying
very simple.
"""

import re
import urllib.parse
from typing import Any

import requests  # type: ignore

from . import base


def _truncate(text: str, max_sentences: int) -> str:
    """Naively keep roughly the first N sentences to stay short."""
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return " ".join(parts[:max_sentences])


class WikiTool(base.Tool):
    name = "wiki_lookup"

    def schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": "Look up a concise summary of a topic on Wikipedia.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "topic": {"type": "string", "description": "topic to look up"},
                    },
                    "required": ["topic"],
                },
            },
        }

    def run(self, **kwargs) -> dict[str, Any]:
        topic: str = kwargs.get("topic", "")

        print(f'[Searching Wikipedia for "{topic}"...]')

        title_encoded = urllib.parse.quote(topic.strip().replace(" ", "_"))
        url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{title_encoded}"

        response = requests.get(url, timeout=8)
        if response.status_code != 200:
            return {"error": f"status {response.status_code}"}

        data = response.json()
        page_title = data.get("title") or topic
        extract = data.get("extract") or ""

        return {"title": page_title, "summary": _truncate(extract, max_sentences=10)}
