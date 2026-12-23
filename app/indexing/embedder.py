"""Local embedding interface and sentence-transformers implementation."""

from typing import Protocol


class Embedder(Protocol):
    """Minimal embedding contract so tests can substitute a fast fake embedder."""

    model_name: str
    dim: int

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of code chunk strings into float vectors."""
        ...

    def embed_query(self, text: str) -> list[float]:
        """Embed a single user question into a float vector."""
        ...


class LocalSentenceTransformerEmbedder:
    """Lazy-loading local CPU embedder using sentence-transformers."""

    def __init__(self, model_name: str, expected_dim: int) -> None:
        self.model_name = model_name
        self.dim = expected_dim
        self._model = None

    def _load_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        return self._model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._load_model()
        vectors = model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        result = [vec.tolist() for vec in vectors]
        if result and len(result[0]) != self.dim:
            raise ValueError(
                f"Embedding dimension mismatch: expected {self.dim}, got {len(result[0])} "
                f"from {self.model_name}."
            )
        return result

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]
