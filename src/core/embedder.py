"""
Embedder: a tiny OpenAI wrapper for embeddings.
"""


from openai import OpenAI

from . import config

_client = OpenAI(api_key=config.OPENAI_API_KEY)

def embed(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []

    response = _client.embeddings.create(model=config.EMBEDDING_MODEL, input=texts)

    return [item.embedding for item in response.data]
