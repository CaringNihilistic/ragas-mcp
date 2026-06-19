from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    anthropic_api_key: str = Field(..., alias="ANTHROPIC_API_KEY")
    judge_model: str = Field("claude-opus-4-8", alias="JUDGE_MODEL")

    embedding_backend: Literal["local", "openai", "voyage"] = Field("local", alias="EMBEDDING_BACKEND")
    embedding_model: str = Field("BAAI/bge-small-en-v1.5", alias="EMBEDDING_MODEL")
    openai_api_key: str | None = Field(None, alias="OPENAI_API_KEY")
    voyage_api_key: str | None = Field(None, alias="VOYAGE_API_KEY")

    db_path: str = Field("./ragas_runs.db", alias="DB_PATH")
    max_concurrency: int = Field(5, alias="MAX_CONCURRENCY")

    default_retriever: str | None = Field(None, alias="DEFAULT_RETRIEVER")
    default_generator: str | None = Field(None, alias="DEFAULT_GENERATOR")


@lru_cache
def get_settings() -> Settings:
    return Settings()
