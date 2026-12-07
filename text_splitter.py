"""Split document text into overlapping, searchable pieces."""


def split_text(text: str, chunk_size: int = 800, overlap: int = 120) -> list[str]:
    """Split text by character count, keeping a little context between chunks."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be non-negative and smaller than chunk_size.")

    cleaned_text = " ".join(text.split())
    chunks = []
    start = 0
    while start < len(cleaned_text):
        end = min(start + chunk_size, len(cleaned_text))
        chunk = cleaned_text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == len(cleaned_text):
            break
        start = end - overlap
    return chunks
