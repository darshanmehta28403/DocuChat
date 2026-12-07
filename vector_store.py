"""Store vectors and their source text in a FAISS similarity index."""

import faiss
import numpy as np


class VectorStore:
    """A small in-memory FAISS index whose rows align with chunk records."""

    def __init__(self, dimension: int):
        # Normalized vectors + inner product give cosine similarity ranking.
        self.index = faiss.IndexFlatIP(dimension)
        self.records: list[dict[str, str]] = []

    def add(self, vectors, chunks: list[str], source_name: str) -> None:
        if len(vectors) != len(chunks):
            raise ValueError("Each chunk must have exactly one embedding.")
        if not chunks:
            return

        vectors = np.asarray(vectors, dtype="float32")
        if vectors.ndim != 2 or vectors.shape[1] != self.index.d:
            raise ValueError("Embedding dimensions do not match this vector store.")
        self.index.add(vectors)
        self.records.extend(
            {"text": chunk, "source": source_name} for chunk in chunks
        )

    def search(self, query_vector, top_k: int = 3) -> list[dict[str, str | float]]:
        if not self.records:
            return []
        query = np.asarray(query_vector, dtype="float32").reshape(1, -1)
        if query.shape[1] != self.index.d:
            raise ValueError("Query embedding dimension does not match this vector store.")

        count = min(top_k, len(self.records))
        scores, positions = self.index.search(query, count)
        results = []
        for score, position in zip(scores[0], positions[0]):
            if position >= 0:
                results.append({**self.records[int(position)], "score": float(score)})
        return results
