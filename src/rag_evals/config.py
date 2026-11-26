from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RAG_", extra="ignore")

    database_url: str = "postgresql+asyncpg://rag:rag@localhost:5432/rag"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384
    chunk_tokens: int = 220
    chunk_overlap: int = 40
    candidates_per_retriever: int = 50
    rrf_k: int = 60
    top_k: int = 6
    answer_model: str = "claude-haiku-5-5"
    answer_effort: Literal["low", "medium", "high", "xhigh", "max"] = "low"
    answer_max_tokens: int = 4096


@lru_cache
def get_settings() -> Settings:
    return Settings()
