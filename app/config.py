from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # LLM / Embedding provider: "mock" | "openai"
    llm_provider: str = "mock"
    openai_api_key: str | None = None
    embedding_model: str = "text-embedding-3-small"
    chat_model: str = "gpt-4o-mini"
    embedding_dim: int = 1536

    # Storage
    milvus_uri: str = "./data/milvus.db"
    sqlite_path: str = "./data/sessions.db"

    # RAG
    chunk_size: int = 500
    chunk_overlap: int = 80
    top_k: int = 4

    # Cache
    cache_ttl_seconds: int = 300
    # Reuse a cached answer when question similarity exceeds this threshold.
    # The appropriate value depends on the embedding model and the documents.
    semantic_cache_threshold: float = 0.5

    # Session
    history_limit: int = 10

    # Resilience (retry + circuit breaker around external provider calls)
    retry_max_attempts: int = 3
    retry_backoff_seconds: float = 0.5
    circuit_failure_threshold: int = 5
    circuit_reset_seconds: float = 30.0


settings = Settings()
