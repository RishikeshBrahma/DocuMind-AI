"""Page-aware text chunking for RAG."""
from loguru import logger
import hashlib


class TextChunker:
    """Split document text into chunks for embedding."""

    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 64,
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk_pages(
        self, pages: dict[int, str], document_id: int = 0,
        filename: str = "", source_type: str = "text",
    ) -> list[dict]:
        """Split page text into overlapping chunks.

        Args:
            pages: Dictionary mapping page numbers to text.
            document_id: ID of the source document.

        Returns:
            List of chunk dicts with text, page, and metadata.
        """
        chunks = []
        for page_num, text in pages.items():
            page_chunks = self._split_text(text)
            for idx, chunk_text in enumerate(page_chunks):
                identity = f"{document_id}:{page_num}:{source_type}:{idx}:{chunk_text}"
                chunk_id = hashlib.sha256(identity.encode("utf-8")).hexdigest()
                chunks.append({
                    "text": chunk_text,
                    "document_id": document_id,
                    "filename": filename,
                    "page_number": page_num,
                    "source_type": source_type,
                    "chunk_id": chunk_id,
                    "chunk_index": idx,
                    "metadata": {
                        "source_page": page_num,
                        "document_id": document_id,
                        "filename": filename,
                        "source_type": source_type,
                        "chunk_id": chunk_id,
                    },
                })

        logger.info(
            f"Created {len(chunks)} chunks from {len(pages)} pages "
            f"(doc_id={document_id})"
        )
        return chunks

    def _split_text(self, text: str) -> list[str]:
        """Split text into overlapping chunks by character count."""
        if len(text) <= self.chunk_size:
            return [text] if text.strip() else []

        chunks = []
        start = 0
        while start < len(text):
            end = start + self.chunk_size
            # Try to break at sentence boundary
            if end < len(text):
                boundary = text.rfind(".", start, end)
                if boundary > start:
                    end = boundary + 1
            chunks.append(text[start:end].strip())
            start = end - self.chunk_overlap
        return [c for c in chunks if c]
