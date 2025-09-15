"""
Configuration.

This file centralizes a few constants so the rest of the code stays clean.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

# Load environment variables from .env if present (e.g., OPENAI_API_KEY)
load_dotenv()


OPENAI_API_KEY: str | None = os.getenv("OPENAI_API_KEY")


CHAT_MODEL: str = "gpt-5-mini"  # Must support function calling
EMBEDDING_MODEL: str = "text-embedding-3-small"


# Resolve important paths relative to this file.
DATA_DIR: Path = Path("data")
DOCS_DIR: Path = DATA_DIR / "docs"
RAG_INDEX_PATH: Path = DATA_DIR / "rag.json"

RAG_TOP_K: int = 3
MAX_TOOL_STEPS_PER_TURN: int = 6
