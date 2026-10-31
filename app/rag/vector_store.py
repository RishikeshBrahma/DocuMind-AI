"""FAISS vector store with consistency-checked persistence."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
from uuid import uuid4

import faiss
import numpy as np
from loguru import logger

from app.rag.embeddings import EmbeddingModel
from app.observability import get_build_id, get_request_id


class VectorStoreError(RuntimeError):
    """Raised when vector data cannot safely be read or searched."""


class VectorStore:
    """FAISS-based vector store for document chunks."""

    FORMAT_VERSION = 2

    def __init__(self, index_dir: str, embedding_model: EmbeddingModel | None = None):
        self.index_dir = Path(index_dir)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.embedding_model = embedding_model or EmbeddingModel()
        self.index: faiss.IndexFlatIP | None = None
        self.metadata: list[dict] = []
        self.loaded = False
        self.catalog_hash: str | None = None

    def build_index(self, chunks: list[dict], *, catalog_hash: str | None = None) -> None:
        """Build locally, then publish a matched index/metadata snapshot atomically."""
        started = time.perf_counter()
        next_metadata = [dict(chunk) for chunk in chunks]
        if not chunks:
            self.metadata = next_metadata
            self.catalog_hash = catalog_hash
            self.index = None
            self.loaded = True
            return
        embedding_started = time.perf_counter()
        logger.info(json.dumps({
            "event": "rag_index_stage_started", "stage": "embedding_generation",
            "request_id": get_request_id(), "build_id": get_build_id(),
            "catalog_hash": catalog_hash, "chunk_count": len(chunks),
        }, sort_keys=True, separators=(",", ":")))
        embeddings = np.asarray(self.embedding_model.embed([c["text"] for c in chunks]), dtype=np.float32)
        embedding_ms = round((time.perf_counter() - embedding_started) * 1000, 2)
        if embeddings.ndim != 2 or embeddings.shape[0] != len(chunks):
            raise VectorStoreError("Embedding output does not match the chunk metadata.")
        faiss.normalize_L2(embeddings)
        next_index = faiss.IndexFlatIP(int(embeddings.shape[1]))
        next_index.add(embeddings)
        self.index = next_index
        self.metadata = next_metadata
        self.catalog_hash = catalog_hash
        self.loaded = True
        logger.info(json.dumps({
            "event": "vector_index_built", "vector_count": len(chunks),
            "request_id": get_request_id(), "build_id": get_build_id(),
            "catalog_hash": catalog_hash,
            "dimension": int(embeddings.shape[1]), "embedding_ms": embedding_ms,
            "index_build_ms": round((time.perf_counter() - embedding_started) * 1000 - embedding_ms, 2),
            "total_ms": round((time.perf_counter() - started) * 1000, 2),
        }, sort_keys=True, separators=(",", ":")))

    @staticmethod
    def _digest(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()

    def search(self, query: str, top_k: int = 5, document_ids: list[int] | tuple[int, ...] | None = None) -> list[dict]:
        """Return nearest chunks, safely handling an empty index and bounded top-k."""
        if top_k <= 0:
            return []
        if not self.loaded and not self.load():
            return []
        if self.index is None or not self.metadata:
            return []
        query_embedding = np.asarray(self.embedding_model.embed_query(query), dtype=np.float32).reshape(1, -1)
        if query_embedding.shape[1] != self.index.d:
            raise VectorStoreError("Query embedding dimension differs from the saved index.")
        faiss.normalize_L2(query_embedding)
        scores, indices = self.index.search(query_embedding, min(top_k, len(self.metadata)))
        allowed = set(document_ids) if document_ids is not None else None
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if 0 <= idx < len(self.metadata):
                result = dict(self.metadata[idx])
                if allowed is not None and result.get("document_id") not in allowed:
                    continue
                result["score"] = float(score)
                results.append(result)
        return results

    def get_chunks(
        self,
        *,
        document_ids: list[int] | tuple[int, ...] | None = None,
        source_type: str | None = None,
    ) -> list[dict]:
        """Return persisted chunk metadata matching narrow provenance filters.

        This supports deterministic lookups (such as a labeled table row) without
        embedding or searching unrelated chunks. It never changes the index.
        """
        if not self.loaded:
            self.load()
        if document_ids == [] or not self.metadata:
            return []
        allowed_documents = set(document_ids) if document_ids is not None else None
        return [
            dict(chunk)
            for chunk in self.metadata
            if (allowed_documents is None or chunk.get("document_id") in allowed_documents)
            and (source_type is None or chunk.get("source_type") == source_type)
        ]

    def save(self) -> None:
        """Write a matched index/metadata pair, committing a checksum manifest last."""
        self.index_dir.mkdir(parents=True, exist_ok=True)
        generation = uuid4().hex
        index_path = self.index_dir / f"index-{generation}.faiss"
        metadata_path = self.index_dir / f"metadata-{generation}.json"
        manifest_path = self.index_dir / "manifest.json"
        fd, metadata_tmp_name = tempfile.mkstemp(dir=self.index_dir, suffix=".json.tmp")
        os.close(fd)
        metadata_tmp = Path(metadata_tmp_name)
        index_tmp = self.index_dir / f".index-{os.getpid()}.faiss.tmp"
        manifest_tmp = self.index_dir / f".manifest-{os.getpid()}.json.tmp"
        try:
            metadata_tmp.write_text(json.dumps(self.metadata, ensure_ascii=False), encoding="utf-8")
            if self.index is not None:
                faiss.write_index(self.index, str(index_tmp))
            metadata_hash = self._digest(metadata_tmp)
            index_hash = self._digest(index_tmp) if self.index is not None else None
            manifest = {
                "format_version": self.FORMAT_VERSION,
                "count": len(self.metadata),
                "dimension": self.index.d if self.index is not None else 0,
                "embedding_model": getattr(self.embedding_model, "model_name", None),
                "metadata_sha256": metadata_hash,
                "index_sha256": index_hash,
                "catalog_hash": self.catalog_hash,
                "index_file": index_path.name if self.index is not None else None,
                "metadata_file": metadata_path.name,
            }
            manifest_tmp.write_text(json.dumps(manifest), encoding="utf-8")
            if self.index is not None:
                os.replace(index_tmp, index_path)
            os.replace(metadata_tmp, metadata_path)
            # The manifest is the sole commit point: readers see the complete
            # previous generation or the complete new generation.
            os.replace(manifest_tmp, manifest_path)
        finally:
            for path in (metadata_tmp, index_tmp, manifest_tmp):
                if path.exists():
                    path.unlink()

    def load(self) -> bool:
        """Load the persisted index and record load duration and outcome."""
        started = time.perf_counter()
        loaded = self._load()
        logger.info(json.dumps({
            "event": "vector_index_load", "loaded": loaded,
            "request_id": get_request_id(), "build_id": get_build_id(),
            "catalog_hash": self.catalog_hash,
            "vector_count": len(self.metadata) if loaded else 0,
            "latency_ms": round((time.perf_counter() - started) * 1000, 2),
        }, sort_keys=True, separators=(",", ":")))
        return loaded

    def _load(self) -> bool:
        """Load only when checksums, format, counts, and embedding model agree."""
        self.index = None
        self.metadata = []
        self.catalog_hash = None
        self.loaded = False
        manifest_path = self.index_dir / "manifest.json"
        try:
            if not manifest_path.is_file():
                return False
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            version = manifest.get("format_version")
            if version not in (1, self.FORMAT_VERSION):
                return False
            if version == 1:
                index_path = self.index_dir / "index.faiss"
                metadata_path = self.index_dir / "metadata.json"
            else:
                index_name = manifest.get("index_file")
                metadata_name = manifest.get("metadata_file")
                # Only allow direct children of index_dir from a manifest.
                if (not isinstance(metadata_name, str) or Path(metadata_name).name != metadata_name
                        or (index_name is not None and
                            (not isinstance(index_name, str) or Path(index_name).name != index_name))):
                    return False
                metadata_path = self.index_dir / metadata_name
                index_path = self.index_dir / index_name if index_name else None
            if not metadata_path.is_file():
                return False
            if manifest.get("metadata_sha256") != self._digest(metadata_path):
                return False
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            if (not isinstance(metadata, list) or len(metadata) != manifest.get("count")
                    or any(not isinstance(item, dict)
                           or not isinstance(item.get("text"), str)
                           or not isinstance(item.get("document_id"), int)
                           or not isinstance(item.get("page_number"), int)
                           for item in metadata)):
                return False
            count = len(metadata)
            if count == 0:
                if (index_path is not None and index_path.exists()) or manifest.get("dimension") != 0:
                    return False
                self.metadata = []
                self.loaded = True
                self.catalog_hash = manifest.get("catalog_hash")
                return True
            if (index_path is None or not index_path.is_file()
                    or manifest.get("index_sha256") != self._digest(index_path)):
                return False
            index = faiss.read_index(str(index_path))
            if index.ntotal != count or index.d != manifest.get("dimension"):
                return False
            expected_model = getattr(self.embedding_model, "model_name", None)
            saved_model = manifest.get("embedding_model")
            if expected_model and expected_model != saved_model:
                return False
            self.index, self.metadata = index, metadata
            self.catalog_hash = manifest.get("catalog_hash")
            self.loaded = True
            logger.info(f"Vector store loaded: {index.ntotal} vectors")
            return True
        except Exception as exc:
            logger.warning(f"Vector store load rejected ({type(exc).__name__})")
            self.index = None
            self.metadata = []
            self.loaded = False
            return False
