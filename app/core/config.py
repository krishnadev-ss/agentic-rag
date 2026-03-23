from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import List, Literal, Optional

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    app_name: str = Field(default="agentic-rag", alias="APP_NAME")
    app_env: str = Field(default="development", alias="APP_ENV")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")

    llm_provider: Literal["openai", "mock"] = Field(default="openai", alias="LLM_PROVIDER")
    openai_api_key: Optional[SecretStr] = Field(default=None, alias="OPENAI_API_KEY")
    openai_model: str = Field(default="gpt-4.1-mini", alias="OPENAI_MODEL")
    verifier_model: str = Field(default="gpt-4.1-mini", alias="VERIFIER_MODEL")
    openai_embedding_model: str = Field(
        default="text-embedding-3-small",
        alias="OPENAI_EMBEDDING_MODEL",
    )

    embedding_provider: Literal["openai", "local"] = Field(
        default="openai",
        alias="EMBEDDING_PROVIDER",
    )
    local_embedding_model: str = Field(
        default="BAAI/bge-small-en-v1.5",
        alias="LOCAL_EMBEDDING_MODEL",
    )

    vector_store_backend: Literal["faiss", "pinecone"] = Field(
        default="faiss",
        alias="VECTOR_STORE_BACKEND",
    )
    faiss_index_dir: Path = Field(default=Path("storage/faiss"), alias="FAISS_INDEX_DIR")
    pinecone_api_key: Optional[SecretStr] = Field(default=None, alias="PINECONE_API_KEY")
    pinecone_index_name: str = Field(default="agentic-rag", alias="PINECONE_INDEX_NAME")
    pinecone_namespace: str = Field(default="default", alias="PINECONE_NAMESPACE")

    postgres_dsn: str = Field(
        default="postgresql+asyncpg://agentic_rag:agentic_rag@localhost:5432/agentic_rag",
        alias="POSTGRES_DSN",
    )
    redis_url: str = Field(default="redis://localhost:6379/0", alias="REDIS_URL")

    chunk_size: int = Field(default=700, alias="CHUNK_SIZE")
    chunk_overlap: int = Field(default=120, alias="CHUNK_OVERLAP")
    retrieval_top_k: int = Field(default=24, alias="RETRIEVAL_TOP_K")
    rerank_top_n: int = Field(default=5, alias="RERANK_TOP_N")
    max_reasoning_steps: int = Field(default=4, alias="MAX_REASONING_STEPS")
    max_retrieval_retries: int = Field(default=1, alias="MAX_RETRIEVAL_RETRIES")
    session_ttl_seconds: int = Field(default=86400, alias="SESSION_TTL_SECONDS")
    cache_ttl_seconds: int = Field(default=900, alias="CACHE_TTL_SECONDS")

    auto_ingest_sample_data: bool = Field(default=True, alias="AUTO_INGEST_SAMPLE_DATA")
    allowed_db_tables: List[str] = Field(
        default_factory=lambda: [
            "customer_orders",
            "memory_records",
            "document_records",
            "query_runs",
        ],
        alias="ALLOWED_DB_TABLES",
    )

    @field_validator("allowed_db_tables", mode="before")
    @classmethod
    def split_allowed_tables(cls, value):
        if isinstance(value, str):
            return [item.strip() for item in value.split(",") if item.strip()]
        return value

    @property
    def effective_openai_key(self) -> Optional[str]:
        if self.openai_api_key is None:
            return None
        return self.openai_api_key.get_secret_value()

    @property
    def effective_pinecone_key(self) -> Optional[str]:
        if self.pinecone_api_key is None:
            return None
        return self.pinecone_api_key.get_secret_value()


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    settings.faiss_index_dir.mkdir(parents=True, exist_ok=True)
    return settings
