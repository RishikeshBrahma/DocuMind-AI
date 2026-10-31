"""DocuMind-AI FastAPI Application."""
import json
import time
from uuid import uuid4
from contextlib import asynccontextmanager
from urllib.parse import urlsplit

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger

from app.api.routes import auth, conversations, documents, extraction, validation, review, research, exports
from app.config import settings
from app.database.session import init_db
from app.observability import reset_request_id, set_request_id
from app.rag.index_jobs import IndexBuildManager
from app.rag.research_jobs import ResearchJobManager


def _validate_security_config(config=settings) -> None:
    """Refuse unsafe production configuration before serving requests."""
    environment = config.ENVIRONMENT.casefold()
    if environment not in {"development", "test", "production"}:
        raise RuntimeError("ENVIRONMENT must be development, test, or production.")
    if getattr(config, "API_WORKERS", 1) != 1:
        raise RuntimeError("DocuMind currently supports exactly one API worker.")
    if environment != "production":
        return
    if config.DEBUG:
        raise RuntimeError("Production startup requires DEBUG=false.")
    if not (config.SUPABASE_JWT_JWKS_URL or config.SUPABASE_JWT_SECRET):
        raise RuntimeError("Production startup requires SUPABASE_JWT_JWKS_URL or SUPABASE_JWT_SECRET.")
    origins = [origin.strip() for origin in config.FRONTEND_ORIGIN.split(",") if origin.strip()]
    if not origins or "*" in origins:
        raise RuntimeError("Production startup requires explicit FRONTEND_ORIGIN; wildcard origins are not allowed.")
    for origin in origins:
        parsed = urlsplit(origin)
        if not parsed.netloc or parsed.path not in {"", "/"} or (parsed.scheme != "https" and parsed.hostname not in {"localhost", "127.0.0.1"}):
            raise RuntimeError("Production FRONTEND_ORIGIN values must be HTTPS origins (loopback HTTP is allowed for local testing).")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan events."""
    logger.info("Starting DocuMind-AI...")
    _validate_security_config()
    await init_db()
    app.state.index_build_manager = IndexBuildManager()
    await app.state.index_build_manager.recover_abandoned()
    app.state.research_job_manager = ResearchJobManager(app.state.index_build_manager)
    await app.state.research_job_manager.start()
    logger.info("Database initialized.")
    yield
    logger.info("Shutting down DocuMind-AI...")
    await app.state.research_job_manager.shutdown()
    await app.state.index_build_manager.shutdown()


app = FastAPI(
    title="DocuMind-AI",
    description="Intelligent Document Processing & Research Platform",
    version="1.0.0",
    docs_url=None if settings.ENVIRONMENT.casefold() == "production" else "/docs",
    redoc_url=None if settings.ENVIRONMENT.casefold() == "production" else "/redoc",
    openapi_url=None if settings.ENVIRONMENT.casefold() == "production" else "/openapi.json",
    lifespan=lifespan,
)


@app.middleware("http")
async def log_long_api_operations(request, call_next):
    """Trace synchronous upload and research request duration/failure class."""
    path = request.url.path
    if path not in {
        "/api/documents/upload", "/api/research/ask", "/api/research/summarize",
        "/api/research/compare", "/api/research/index",
    }:
        return await call_next(request)
    started = time.perf_counter()
    request_id = uuid4().hex
    request_token = set_request_id(request_id)
    logger.info(json.dumps({
        "event": "api_operation_started", "operation": path,
        "request_id": request_id,
    }, sort_keys=True, separators=(",", ":")))
    try:
        response = await call_next(request)
    except Exception as exc:
        logger.exception(json.dumps({
            "event": "api_operation_failed", "operation": path,
            "request_id": request_id,
            "elapsed_ms": round((time.perf_counter() - started) * 1000, 2),
            "failure_category": type(exc).__name__,
        }, sort_keys=True, separators=(",", ":")))
        reset_request_id(request_token)
        raise
    logger.info(json.dumps({
        "event": "api_operation_complete", "operation": path,
        "request_id": request_id,
        "elapsed_ms": round((time.perf_counter() - started) * 1000, 2),
        "http_status": response.status_code,
        "failure_category": "http_error" if response.status_code >= 400 else None,
    }, sort_keys=True, separators=(",", ":")))
    response.headers["X-Request-ID"] = request_id
    reset_request_id(request_token)
    return response

app.add_middleware(
    CORSMiddleware,
    # Narrow CORS: never combine a wildcard origin with credentials. Only the
    # configured Next.js frontend origin(s) may call the API with auth cookies/headers.
    allow_origins=[origin.strip() for origin in settings.FRONTEND_ORIGIN.split(",") if origin.strip()],
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type", "X-Request-ID"],
)

# Register routes
app.include_router(auth.router, prefix="/api/auth", tags=["Auth"])
app.include_router(documents.router, prefix="/api/documents", tags=["Documents"])
app.include_router(extraction.router, prefix="/api/extraction", tags=["Extraction"])
app.include_router(validation.router, prefix="/api/validation", tags=["Validation"])
app.include_router(review.router, prefix="/api/review", tags=["Review"])
app.include_router(research.router, prefix="/api/research", tags=["Research"])
app.include_router(exports.router, prefix="/api/exports", tags=["Exports"])
app.include_router(conversations.router, prefix="/api/conversations", tags=["Conversations"])


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "service": "DocuMind-AI"}
