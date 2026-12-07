"""Embedding model factory."""
from functools import lru_cache

from langchain_core.embeddings import DeterministicFakeEmbedding, Embeddings


@lru_cache(maxsize=4)
def get_embeddings(provider: str, model_name: str) -> Embeddings:
    if provider == "fake":
        # Offline embeddings for tests: same text -> same vector, no download.
        return DeterministicFakeEmbedding(size=384)
    if provider == "huggingface":
        from langchain_huggingface import HuggingFaceEmbeddings  # heavy import, keep lazy

        return HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},  # cosine similarity
        )
    raise ValueError(f"Unknown embedding provider: {provider}")
