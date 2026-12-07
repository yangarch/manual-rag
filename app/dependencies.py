from dataclasses import dataclass

from fastapi import Request

from app.config import Settings
from app.providers import build_embedding_provider, build_llm_provider
from app.services.cache import ResponseCache, SemanticCache
from app.services.ingestion import IngestionService
from app.services.jobs import JobManager
from app.services.rag import RAGService
from app.services.resilience import (
    CircuitBreaker,
    ResilientEmbeddingProvider,
    ResilientLLMProvider,
)
from app.services.sessions import SessionStore


@dataclass
class Container:
    job_manager: JobManager
    rag_service: RAGService
    session_store: SessionStore


def _wrap_embedding(provider, settings: Settings) -> ResilientEmbeddingProvider:
    breaker = CircuitBreaker(
        settings.circuit_failure_threshold, settings.circuit_reset_seconds
    )
    return ResilientEmbeddingProvider(
        provider, breaker, settings.retry_max_attempts, settings.retry_backoff_seconds
    )


def _wrap_llm(provider, settings: Settings) -> ResilientLLMProvider:
    breaker = CircuitBreaker(
        settings.circuit_failure_threshold, settings.circuit_reset_seconds
    )
    return ResilientLLMProvider(
        provider, breaker, settings.retry_max_attempts, settings.retry_backoff_seconds
    )


def build_container(settings: Settings) -> Container:
    # Imported lazily so importing this module (e.g. in HTTP-layer tests) does
    # not require the Milvus dependency until a real container is built.
    from app.services.vectorstore import VectorStore

    embedder = _wrap_embedding(build_embedding_provider(settings), settings)
    llm = _wrap_llm(build_llm_provider(settings), settings)
    store = VectorStore(uri=settings.milvus_uri, dim=embedder.dim)
    cache = ResponseCache(settings.cache_ttl_seconds)
    semantic_cache = SemanticCache(
        settings.cache_ttl_seconds, settings.semantic_cache_threshold
    )
    sessions = SessionStore(settings.sqlite_path)

    ingestion = IngestionService(
        embedder, store, settings.chunk_size, settings.chunk_overlap
    )
    job_manager = JobManager(ingestion.process)
    rag_service = RAGService(
        embedder,
        llm,
        store,
        cache,
        semantic_cache,
        sessions,
        settings.top_k,
        settings.history_limit,
    )
    return Container(
        job_manager=job_manager, rag_service=rag_service, session_store=sessions
    )


def get_job_manager(request: Request) -> JobManager:
    return request.app.state.container.job_manager


def get_rag_service(request: Request) -> RAGService:
    return request.app.state.container.rag_service


def get_session_store(request: Request) -> SessionStore:
    return request.app.state.container.session_store
