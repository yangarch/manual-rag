from app.config import Settings
from app.config import settings as default_settings
from app.providers.base import EmbeddingProvider, LLMProvider


def _require_openai_key(settings: Settings) -> None:
    if not settings.openai_api_key:
        raise RuntimeError("LLM_PROVIDER=openai requires OPENAI_API_KEY")


def build_embedding_provider(settings: Settings = default_settings) -> EmbeddingProvider:
    if settings.llm_provider == "openai":
        _require_openai_key(settings)
        from app.providers.openai import OpenAIEmbeddingProvider

        return OpenAIEmbeddingProvider(settings)
    from app.providers.mock import MockEmbeddingProvider

    return MockEmbeddingProvider(settings.embedding_dim)


def build_llm_provider(settings: Settings = default_settings) -> LLMProvider:
    if settings.llm_provider == "openai":
        _require_openai_key(settings)
        from app.providers.openai import OpenAILLMProvider

        return OpenAILLMProvider(settings)
    from app.providers.mock import MockLLMProvider

    return MockLLMProvider()
