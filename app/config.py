"""App settings, read from environment variables or a .env file."""
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # LLM: "gemini" or "openai"
    llm_provider: str = "gemini"
    google_api_key: str = ""
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    gemini_model: str = "gemini-2.5-flash"
    llm_temperature: float = 0.2

    # Embeddings: "huggingface" in real use, "fake" for offline tests
    embedding_provider: str = "huggingface"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    # Vector stores. Every uploaded PDF is indexed into each backend listed here,
    # so you can switch between them per question and compare.
    vector_backends: str = "chroma,faiss"
    default_backend: str = "chroma"

    # Chunking / retrieval (values picked after the RAGAS sweep, see eval/)
    chunk_size: int = 800
    chunk_overlap: int = 120
    top_k: int = 4
    prompt_variant: str = "strict"  # "strict" | "concise"

    # Chat memory: how many past messages to use for follow-up questions
    history_messages: int = 6

    # Storage
    data_dir: Path = Path("data")
    max_upload_mb: int = 25

    # Load the embedding model and default index in a background thread at
    # startup. Off: they load on the first request that needs them.
    warm_up: bool = True

    @property
    def backends(self) -> list[str]:
        return [b.strip().lower() for b in self.vector_backends.split(",") if b.strip()]

    @property
    def upload_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def sqlite_path(self) -> Path:
        return self.data_dir / "studyrag.db"


@lru_cache
def get_settings() -> Settings:
    return Settings()
