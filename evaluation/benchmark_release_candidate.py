"""Repeatable, offline synthetic benchmark for release-candidate hot paths.

Uses the locally cached embedding model and an isolated temporary SQLite/index
directory. The extraction client is a deterministic stub; no provider call is
made, so extraction timings exclude LLM latency. Research timing covers durable
answer-result persistence, not indexing, retrieval, or provider generation.

NOTE: this harness targets the pre-Supabase SQLite/FAISS backend that produced the
``benchmark.release-candidate.20261030*.json`` artifacts. The backend now runs only
on Supabase Postgres + pgvector, so it refuses to run until it is ported to an
isolated Postgres test database (see ``tests/conftest.py``).
"""
from __future__ import annotations

import argparse
import asyncio
import ctypes
import json
import os
from pathlib import Path
import platform
import statistics
import sys
import tempfile
import time
from types import SimpleNamespace
from uuid import uuid4

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _peak_working_set_bytes() -> int | None:
    if os.name != "nt":
        return None

    class MemoryCounters(ctypes.Structure):
        _fields_ = [
            ("cb", ctypes.c_uint32), ("PageFaultCount", ctypes.c_uint32),
            ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    counters = MemoryCounters()
    counters.cb = ctypes.sizeof(counters)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    get_info = psapi.GetProcessMemoryInfo
    get_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(MemoryCounters), ctypes.c_uint32]
    get_info.restype = ctypes.c_int
    process = ctypes.WinDLL("kernel32", use_last_error=True).GetCurrentProcess()
    if not get_info(process, ctypes.byref(counters), counters.cb):
        return None
    return int(counters.PeakWorkingSetSize)


def _synthetic_documents(count: int = 8) -> list[SimpleNamespace]:
    documents = []
    for document_id in range(1, count + 1):
        pages = []
        for page_number in range(1, 4):
            occupancy = 70 + document_id + page_number
            text = (
                f"Facility {document_id} page {page_number}. Workstations: {80 + document_id} units. "
                f"Occupancy: {occupancy} percent. Inspection date: 2025-04-{page_number:02d}. "
                f"The synthetic report describes safety controls, staffing, access procedures, "
                f"maintenance responsibilities, and recorded site conditions for facility {document_id}."
            )
            pages.append({"page_number": page_number, "text": text, "table_text": ""})
        documents.append(SimpleNamespace(
            id=document_id, filename=f"synthetic-facility-{document_id}.pdf", status="completed",
            page_count=len(pages), processed_text="\n".join(page["text"] for page in pages),
            metadata_json={"pages": pages, "processing": {"status": "completed", "errors": []}},
            version_number=1,
        ))
    return documents


def _timed(function, *args, **kwargs):
    started = time.perf_counter()
    result = function(*args, **kwargs)
    return result, (time.perf_counter() - started) * 1000


async def _run(work: Path) -> dict:
    work.mkdir(parents=True, exist_ok=True)
    for name in ("uploads", "processed", "indices", "exports"):
        (work / name).mkdir(exist_ok=True)
    os.environ.update({
        "DATABASE_URL": f"sqlite+aiosqlite:///{(work / 'benchmark.sqlite').as_posix()}",
        "UPLOAD_DIR": str(work / "uploads"), "PROCESSED_DIR": str(work / "processed"),
        "VECTOR_INDEX_DIR": str(work / "indices"), "EXPORT_DIR": str(work / "exports"),
        "AUTH_ENABLED": "false", "ENVIRONMENT": "test", "DEBUG": "false",
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        "HYBRID_SEARCH_ENABLED": "false", "RERANKER_ENABLED": "false",
    })

    from loguru import logger
    from app.ai.extraction_chain import ExtractionChain
    from app.database.models import Document, ResearchJob
    from app.database.session import async_session_factory, engine, init_db
    from app.export.excel_exporter import ExcelExporter
    from app.rag.embeddings import EmbeddingModel
    from app.rag.indexer import DocumentIndexer
    from app.rag.research_jobs import ResearchJobManager
    from app.rag.retriever import Retriever
    from app.rag.semantic_comparison import compare_document_versions
    from app.rag.vector_store import VectorStore

    if not engine.url.database or Path(engine.url.database).resolve() != (work / "benchmark.sqlite").resolve():
        raise RuntimeError("Benchmark database did not resolve inside the temporary work directory.")
    await init_db()
    try:
        model = EmbeddingModel(local_files_only=True)
        model_dimension = model.dimension
        documents = _synthetic_documents()
        store = VectorStore(str(work / "indices"), model)
        indexer = DocumentIndexer(store)
        log_events: list[str] = []
        sink_id = logger.add(lambda message: log_events.append(str(message)), format="{message}")
        cold_result, cold_wall_ms = _timed(indexer.ensure_current_documents, documents)
        warm_result, warm_wall_ms = _timed(indexer.ensure_current_documents, documents)
        logger.remove(sink_id)

        vector_build = {}
        for line in log_events:
            try:
                event = json.loads(line)
            except (TypeError, json.JSONDecodeError):
                continue
            if event.get("event") == "vector_index_built":
                vector_build = event
        retriever = Retriever(store)
        retrieval_ms = []
        for document in documents:
            query = f"What is the occupancy and workstation count for facility {document.id}?"
            _, elapsed = _timed(retriever.retrieve, query, top_k=5, document_ids=[document.id])
            retrieval_ms.append(elapsed)

        old_doc = SimpleNamespace(
            id=101, filename="synthetic-old.pdf", version_number=1, processed_text="Workstations: 80 units",
            metadata_json={"pages": [{"page_number": 1, "text": "Workstations: 80 units"}]},
        )
        new_doc = SimpleNamespace(
            id=102, filename="synthetic-new.pdf", version_number=2, processed_text="Workstations: 85 units",
            metadata_json={"pages": [{"page_number": 2, "text": "Workstations: 85 units"}]},
        )
        comparison, comparison_ms = _timed(compare_document_versions, old_doc, new_doc)

        class StubExtractionClient:
            async def complete_json(self, **_kwargs):
                return json.dumps({
                    "workstations": 85,
                    "_evidence": {"workstations": {"page_number": 1, "snippet": "Workstations: 85 units"}},
                })

        extraction_doc = SimpleNamespace(
            id=1, filename="synthetic-facility-1.pdf", version_number=1, page_count=1,
            processed_text="Workstations: 85 units",
            metadata_json={"pages": [{"page_number": 1, "text": "Workstations: 85 units"}]},
        )
        fields = [{"name": "workstations", "data_type": "integer", "unit": "units", "required": True}]
        started = time.perf_counter()
        extraction_result = await ExtractionChain(StubExtractionClient()).extract(
            extraction_doc, field_specs=fields,
        )
        extraction_stub_ms = (time.perf_counter() - started) * 1000

        exporter = ExcelExporter(str(work / "exports"))
        extraction_record = SimpleNamespace(
            id=1, document_id=1, extracted_data=extraction_result["data"],
            review_status="approved", template_id=10, template_version=2,
        )
        context = {
            "raw_extracted_data": extraction_result["data"],
            "provenance": extraction_result["provenance"],
            "validation": extraction_result["validation"],
            "reviewer": "benchmark-reviewer", "reviewed_at": "2026-10-30T00:00:00Z",
        }
        _, xlsx_ms = _timed(exporter.export, extraction_record, document=extraction_doc, context=context)
        _, csv_ms = _timed(exporter.export_csv, extraction_record, document=extraction_doc, context=context)

        job_id = uuid4().hex
        benchmark_doc = documents[0]
        async with async_session_factory() as session:
            row = Document(
                filename=benchmark_doc.filename, file_path=str(work / "uploads" / benchmark_doc.filename),
                status="completed", page_count=benchmark_doc.page_count,
                processed_text=benchmark_doc.processed_text, metadata_json=benchmark_doc.metadata_json,
                version_number=1, is_current=True,
            )
            session.add(row)
            await session.flush()
            document_id = row.id
            session.add(ResearchJob(
                id=job_id, dedupe_key=uuid4().hex + uuid4().hex, question="synthetic question",
                document_scope=[document_id], source_versions=[], conversation_history=[], top_k=5,
                status="running", trace_id=uuid4().hex,
            ))
            await session.commit()

        class ReadyIndexManager:
            async def ready_or_enqueue(self, _documents, _store, _user_id):
                return {"status": "ready"}

        class StubAnswerClient:
            async def complete(self, **_kwargs):
                return f"Facility 1 records 81 workstations. [Doc {document_id}, Page 1]"

        import app.rag.qa_chain as qa_chain_module
        import app.rag.research_jobs as research_jobs_module
        original_get_client = qa_chain_module.get_groq_client
        original_get_store = research_jobs_module.get_vector_store
        qa_chain_module.get_groq_client = lambda: StubAnswerClient()
        research_jobs_module.get_vector_store = lambda: store
        manager = ResearchJobManager(index_manager=ReadyIndexManager())
        started = time.perf_counter()
        try:
            manager.submit(job_id)
            job_task = manager._tasks[job_id]
            await job_task
        finally:
            qa_chain_module.get_groq_client = original_get_client
            research_jobs_module.get_vector_store = original_get_store
        job_completion_ms = (time.perf_counter() - started) * 1000
        async with async_session_factory() as session:
            completed_job = await session.get(ResearchJob, job_id)
            if completed_job is None or completed_job.status != "completed":
                raise RuntimeError("Synthetic research-job benchmark did not complete successfully.")

        return {
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "environment": {
                "platform": platform.platform(), "python": platform.python_version(),
                "embedding_model": "all-MiniLM-L6-v2", "embedding_dimension": model_dimension,
                "device": "CPU-only evaluation environment", "auth_enabled": False,
                "database": "temporary isolated SQLite", "network_model_calls": 0,
            },
            "corpus": {"documents": len(documents), "pages_per_document": 3,
                       "chunks": cold_result["chunk_count"], "synthetic": True},
            "index": {
                "cold_total_ms": round(cold_wall_ms, 3), "warm_reuse_ms": round(warm_wall_ms, 3),
                "cold_chunk_generation_ms": cold_result.get("chunk_generation_ms"),
                "cold_catalog_hash_ms": cold_result.get("catalog_hash_ms"),
                "cold_embedding_ms": vector_build.get("embedding_ms"),
                "cold_faiss_construct_ms": vector_build.get("index_build_ms"),
                "cold_index_persist_ms": cold_result.get("index_save_ms"),
                "warm_rebuilt": warm_result["rebuilt"],
            },
            "retrieval": {
                "scope": "one authorized synthetic document per query; dense only; top_k=5",
                "query_count": len(retrieval_ms), "mean_ms": round(statistics.mean(retrieval_ms), 3),
                "median_ms": round(statistics.median(retrieval_ms), 3),
                "max_ms": round(max(retrieval_ms), 3),
            },
            "workflow_timings_ms": {
                "semantic_comparison": round(comparison_ms, 3),
                "extraction_postprocessing_with_instant_stub_provider": round(extraction_stub_ms, 3),
                "research_job_full_local_lifecycle_including_dense_retrieval_and_stub_generation": round(job_completion_ms, 3),
                "xlsx_export": round(xlsx_ms, 3), "csv_export": round(csv_ms, 3),
            },
            "peak_working_set_bytes_process_total": _peak_working_set_bytes(),
            "limits": [
                "Synthetic eight-document corpus; not a production capacity or SLA result.",
                "Extraction stub excludes provider/model latency.",
                "Research timing includes manager lifecycle, database access, local dense retrieval/citation validation, and instant stub generation; it excludes index build and real provider latency.",
                "No reranker loaded; no reranker memory or latency measurement.",
                "Peak working set is process-wide, including interpreter and embedding-model initialization.",
            ],
        }
    finally:
        await engine.dispose()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New JSON artifact path; existing files are never overwritten.")
    args = parser.parse_args()
    parser.exit(2, "This benchmark targets the retired SQLite/FAISS backend and has not "
                   "been ported to Supabase Postgres + pgvector yet.
")
    output = args.output.resolve()
    if PROJECT_ROOT not in output.parents or output.suffix.casefold() != ".json":
        parser.error("Output must be a JSON file inside the repository.")
    if output.exists():
        parser.error(f"Refusing to overwrite existing benchmark artifact: {output}")
    with tempfile.TemporaryDirectory(prefix="documind-release-benchmark-") as temp:
        report = asyncio.run(_run(Path(temp)))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Benchmark artifact: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
