"""Create text embeddings using the local Sentence Transformers model."""

from functools import lru_cache

from sentence_transformers import SentenceTransformer


@lru_cache(maxsize=1)
def get_embedding_model() -> SentenceTransformer:
    """Load the model once per Python process (the first load downloads it)."""
    return SentenceTransformer("all-MiniLM-L6-v2")


def embed_texts(texts: list[str]):
    """Convert multiple text strings to normalized NumPy vectors."""
    if not texts:
        raise ValueError("At least one text is needed to create embeddings.")
    return get_embedding_model().encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
