from abc import ABC, abstractmethod

import numpy as np
from rank_bm25 import BM25Okapi


class EmbeddingModel(ABC):
    """Base interface for all embedding models."""

    vector_size: int = 1024

    @abstractmethod
    def embed_documents(self, texts: list[str]) -> np.ndarray:
        pass

    @abstractmethod
    def embed_query(self, text: str) -> np.ndarray:
        pass


class BGE_M3_Embedding(EmbeddingModel):
    vector_size: int = 1024

    def __init__(self):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer("BAAI/bge-m3")

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=True,
        )

    def embed_query(self, text: str) -> np.ndarray:
        return self.model.encode(
            text,
            normalize_embeddings=True,
        )


class OpenAIEmbedding(EmbeddingModel):
    """Lightweight API-based embeddings (no PyTorch / GPU RAM required)."""

    def __init__(
        self,
        api_key: str,
        model: str = "text-embedding-3-small",
        base_url: str | None = None,
    ):
        from openai import OpenAI

        if not api_key:
            raise ValueError("OPENAI_API_KEY is required when EMBEDDING_PROVIDER=openai.")

        self.client = OpenAI(api_key=api_key, base_url=base_url or None)
        self.model = model
        self.vector_size = 3072 if "3-large" in model else 1536

    @staticmethod
    def _normalize(vectors: np.ndarray) -> np.ndarray:
        if vectors.ndim == 1:
            norm = np.linalg.norm(vectors)
            return vectors / norm if norm > 0 else vectors
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return vectors / norms

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.vector_size), dtype=np.float32)

        response = self.client.embeddings.create(
            model=self.model,
            input=texts,
        )
        vectors = np.array(
            [item.embedding for item in response.data],
            dtype=np.float32,
        )
        return self._normalize(vectors)

    def embed_query(self, text: str) -> np.ndarray:
        response = self.client.embeddings.create(
            model=self.model,
            input=text,
        )
        vector = np.array(response.data[0].embedding, dtype=np.float32)
        return self._normalize(vector)


class BM25SparseRetriever:
    """
    Sparse lexical retrieval using BM25.

    This is intentionally kept separate from the dense
    embedding model.
    """

    def __init__(self):
        self.documents: list[str] = []
        self.bm25: BM25Okapi | None = None

    def fit(self, documents: list[str]) -> None:
        self.documents = documents

        tokenized_documents = [
            self._tokenize(document)
            for document in documents
        ]

        self.bm25 = BM25Okapi(tokenized_documents)

    def search(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[tuple[int, float]]:
        if self.bm25 is None:
            raise RuntimeError(
                "BM25 index has not been initialized. "
                "Call fit() first."
            )

        tokenized_query = self._tokenize(query)

        scores = self.bm25.get_scores(tokenized_query)

        ranked_indices = np.argsort(scores)[::-1]

        results = []

        for index in ranked_indices[:top_k]:
            score = float(scores[index])

            if score <= 0:
                continue

            results.append((int(index), score))

        return results

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return text.lower().split()