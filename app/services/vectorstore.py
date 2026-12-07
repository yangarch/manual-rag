from pymilvus import DataType, MilvusClient


class VectorStore:
    """Milvus Lite-backed store for document chunks. Uses an HNSW index with
    cosine similarity; embeddings are expected to be L2-normalized."""

    def __init__(self, uri: str, dim: int, collection: str = "hr_chunks") -> None:
        self._client = MilvusClient(uri=uri)
        self._collection = collection
        self._dim = dim
        self._ensure_collection()

    def _ensure_collection(self) -> None:
        if not self._client.has_collection(self._collection):
            schema = self._client.create_schema(auto_id=True)
            schema.add_field("id", DataType.INT64, is_primary=True)
            schema.add_field("doc_id", DataType.VARCHAR, max_length=64)
            schema.add_field("chunk_index", DataType.INT64)
            schema.add_field("section", DataType.VARCHAR, max_length=256)
            schema.add_field("text", DataType.VARCHAR, max_length=8192)
            schema.add_field("vector", DataType.FLOAT_VECTOR, dim=self._dim)

            index_params = self._client.prepare_index_params()
            index_params.add_index(
                field_name="vector",
                index_type="HNSW",
                metric_type="COSINE",
                params={"M": 16, "efConstruction": 200},
            )
            self._client.create_collection(
                self._collection, schema=schema, index_params=index_params
            )

        # An existing collection is not auto-loaded on open; load it so search
        # works on restarts with persisted data.
        self._client.load_collection(self._collection)

    def add(
        self,
        doc_id: str,
        texts: list[str],
        sections: list[str],
        vectors: list[list[float]],
    ) -> int:
        rows = [
            {
                "doc_id": doc_id,
                "chunk_index": i,
                "section": section,
                "text": text,
                "vector": vector,
            }
            for i, (text, section, vector) in enumerate(zip(texts, sections, vectors))
        ]
        if rows:
            self._client.insert(self._collection, rows)
        return len(rows)

    def search(self, vector: list[float], top_k: int) -> list[dict]:
        results = self._client.search(
            self._collection,
            data=[vector],
            limit=top_k,
            output_fields=["doc_id", "chunk_index", "section", "text"],
            search_params={"params": {"ef": 64}},
        )
        hits = results[0] if results else []
        # Milvus returns COSINE *distance* (1 - similarity); expose similarity so
        # a higher score means more relevant.
        return [
            {
                "text": hit["entity"]["text"],
                "doc_id": hit["entity"]["doc_id"],
                "chunk_index": hit["entity"]["chunk_index"],
                "section": hit["entity"]["section"],
                "score": 1.0 - hit["distance"],
            }
            for hit in hits
        ]
