from __future__ import annotations

from typing import TYPE_CHECKING

from app.providers.base import EmbeddingProvider
from app.services.chunking import chunk_document

if TYPE_CHECKING:
    from app.services.vectorstore import VectorStore


class IngestionService:
    """Document -> chunks -> embeddings -> vector store.

    Synchronous on purpose: the job worker runs it in a thread so blocking
    embedding/DB calls do not stall the event loop.
    """

    def __init__(
        self,
        embedder: EmbeddingProvider,
        store: VectorStore,
        chunk_size: int,
        chunk_overlap: int,
    ) -> None:
        self._embedder = embedder
        self._store = store
        self._chunk_size = chunk_size
        self._chunk_overlap = chunk_overlap

    def process(self, text: str, doc_id: str) -> int:
        chunks = chunk_document(text, self._chunk_size, self._chunk_overlap)
        if not chunks:
            return 0
        # Embed the heading together with the body so the section title's
        # semantic signal improves retrieval; store the body as the chunk text.
        embed_inputs = [
            f"{c.section}\n{c.text}" if c.section else c.text for c in chunks
        ]
        vectors = self._embedder.embed(embed_inputs)
        texts = [c.text for c in chunks]
        sections = [c.section for c in chunks]
        return self._store.add(doc_id, texts, sections, vectors)
