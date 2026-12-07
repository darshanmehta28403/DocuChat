"""Extract page text from uploaded PDF files."""

from io import BytesIO

from pypdf import PdfReader


def extract_text_from_pdf(pdf_bytes: bytes, filename: str) -> str:
    """Return all extractable text from a PDF's pages.

    The filename is included in errors so the UI can tell the user which file
    needs attention. Scanned/image-only PDFs need OCR, which this small project
    intentionally does not include.
    """
    try:
        reader = PdfReader(BytesIO(pdf_bytes))
        if reader.is_encrypted:
            raise ValueError("The PDF is password-protected.")

        page_text = [page.extract_text() or "" for page in reader.pages]
        text = "\n".join(page_text).strip()
        if not text:
            raise ValueError("No selectable text was found. It may be a scanned PDF.")
        return text
    except ValueError as exc:
        raise ValueError(f"Could not read '{filename}': {exc}") from exc
    except Exception as exc:
        raise ValueError(f"Could not read '{filename}'. Make sure it is a valid PDF.") from exc
