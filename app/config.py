from functools import lru_cache

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    openai_api_key: str | None = Field(default=None, alias="OPENAI_API_KEY")
    openai_base_url: str | None = Field(default=None, alias="OPENAI_BASE_URL")
    llm_model: str = Field(default="gpt-4o-mini", alias="OPENAI_MODEL")
    openai_reasoning_effort: str | None = Field(
        default="none",
        alias="OPENAI_REASONING_EFFORT",
    )
    embedding_provider: str = Field(
        default="local",
        alias="EMBEDDING_PROVIDER",
    )
    embedding_model: str = Field(default="text-embedding-3-small", alias="EMBEDDING_MODEL")
    use_reranker: bool = Field(default=True, alias="USE_RERANKER")

    qdrant_url: str = Field(default="/tmp/qdrant-data", alias="QDRANT_URL")
    qdrant_api_key: str | None = Field(default=None, alias="QDRANT_API_KEY")
    qdrant_collection: str = Field(
        default="hotel_knowledge_base",
        alias="QDRANT_COLLECTION",
    )

    backend_base_url: str = Field(
        default="http://localhost:8000",
        alias="BACKEND_BASE_URL",
    )
    backend_api_key: str | None = Field(
        default=None,
        validation_alias=AliasChoices("AI_SERVICE_KEY", "BACKEND_API_KEY"),
    )
    knowledge_webhook_secret: str | None = Field(
        default=None,
        validation_alias=AliasChoices("KNOWLEDGE_WEBHOOK_SECRET", "AI_WEBHOOK_SECRET"),
    )
    default_hotel_slug: str = Field(
        default="qusour_el_arab",
        alias="DEFAULT_HOTEL_SLUG",
    )

    booking_mode: str = Field(
        default="chat",
        alias="BOOKING_MODE",
    )

    booking_form_base_url: str = Field(
        default="",
        alias="BOOKING_FORM_BASE_URL",
    )

    rag_top_k: int = Field(default=5, alias="RAG_TOP_K")
    chunk_size: int = Field(default=900, alias="CHUNK_SIZE")
    chunk_overlap: int = Field(default=120, alias="CHUNK_OVERLAP")

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()
