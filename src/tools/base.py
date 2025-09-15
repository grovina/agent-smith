"""
A tiny Tool protocol.

Each tool object must provide:
- name: a short string identifier
- schema(): the structure of inputs so we know how to call the tool
- run(**kwargs): run the tool
"""

from typing import Any, Protocol


class Tool(Protocol):
    name: str
    def schema(self) -> dict[str, Any]: ...
    def run(self, **kwargs) -> dict[str, Any]: ...
