"""DocuMind-AI FastAPI Application."""
import json
import time
from uuid import uuid4
from contextlib import asynccontextmanager
from urllib.parse import urlsplit

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger

from app.api.routes import documents, extraction, validation, review, research, exports, auth, conversations
from app.config import settings
from app.database.session import init_db
from app.observability import reset_request_id, set_request_id
from app.rag.index_jobs import IndexBuildManager
from app.rag.research_jobs import ResearchJobManager
from app.security import read_token, read_token_version


def _validate_security_config(config=settings) -> None:
    """Refuse unsafe production configuration before serving requests."""
    environment = config.ENVIRONMENT.casefold()
    if environment not in {"development", "test", "production"}:
        raise RuntimeError("ENVIRONMENT must be development, test, or production.")
    if getattr(config, "API_WORKERS", 1) != 1:
        raise RuntimeError("DocuMind currently supports exactly one API worker.")
    if config.AUTH_ENABLED and (len(config.AUTH_TOKEN_SECRET) < 32 or "replace-with" in config.AUTH_TOKEN_SECRET.casefold()):
        raise RuntimeError("AUTH_TOKEN_SECRET must be a random value of at least 32 characters when AUTH_ENABLED=true.")
    if environment != "production":
        return
    if not config.AUTH_ENABLED:
        raise RuntimeError("Production startup requires AUTH_ENABLED=true.")
    if not getattr(config, "DATABASE_URL", "sqlite").startswith("sqlite"):
        raise RuntimeError("The current production coordination and migration implementation requires SQLite.")
    if config.DEBUG:
        raise RuntimeError("Production startup requires DEBUG=false.")
    origins = [origin.strip() for origin in config.CORS_ALLOWED_ORIGINS.split(",") if origin.strip()]
    if not origins or "*" in origins:
        raise RuntimeError("Production startup requires explicit CORS_ALLOWED_ORIGINS; wildcard origins are not allowed.")
    for origin in origins:
        parsed = urlsplit(origin)
        if not parsed.netloc or parsed.path not in {"", "/"} or (parsed.scheme != "https" and parsed.hostname not in {"localhost", "127.0.0.1"}):
            raise RuntimeError("Production CORS origins must be HTTPS origins (loopback HTTP is allowed for local testing).")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan events."""
    logger.info("Starting DocuMind-AI...")
    _validate_security_config()
    await init_db()
    app.state.index_build_manager = IndexBuildManager()
    await app.state.index_build_manager.start()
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
async def optional_authentication(request: Request, call_next):
    """Enforce bearer auth for all API routes when AUTH_ENABLED is enabled."""
    if request.method == "OPTIONS" or not request.url.path.startswith("/api/") or request.url.path == "/api/auth/login":
        return await call_next(request)
    header = request.headers.get("authorization", "")
    token = header[7:].strip() if header.lower().startswith("bearer ") else ""
    user_id = read_token(token) if token else None
    if not user_id and settings.AUTH_ENABLED:
        from app.database.models import AuditEvent
        from app.database.session import async_session_factory
        from app.observability import get_request_id
        async with async_session_factory() as session:
            session.add(AuditEvent(action="authentication_denied", outcome="denied", request_id=get_request_id(), metadata_json={"path": request.url.path, "method": request.method}))
            await session.commit()
        return JSONResponse(status_code=401, content={"detail": "Authentication required."}, headers={"WWW-Authenticate": "Bearer"})
    if not user_id:
        return await call_next(request)
    from app.database.session import async_session_factory
    from app.database.models import User
    async with async_session_factory() as session:
        user = await session.get(User, user_id)
        if (user is None or not user.is_active or user.role not in {"admin", "editor", "viewer"}
                or user.token_version != read_token_version(token)):
            from app.database.models import AuditEvent
            from app.observability import get_request_id
            session.add(AuditEvent(user_id=user.id if user else None, action="authentication_denied", outcome="denied", request_id=get_request_id(), metadata_json={"path": request.url.path, "method": request.method, "reason": "invalid_session"}))
            await session.commit()
            return JSONResponse(status_code=401, content={"detail": "Session is invalid or expired."})
        if request.url.path == "/api/auth/users" and request.method == "POST" and user.role != "admin":
            return JSONResponse(status_code=403, content={"detail": "Administrator role required."})
        request.state.user_id = user.id
        request.state.user_role = user.role
        request.state.user_email = user.email
    return await call_next(request)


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
    allow_origins=([origin.strip() for origin in settings.CORS_ALLOWED_ORIGINS.split(",") if origin.strip()]
                   if settings.ENVIRONMENT.casefold() == "production" else ["*"]),
    allow_credentials=False,
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type", "X-Request-ID"],
)

# Register routes
app.include_router(documents.router, prefix="/api/documents", tags=["Documents"])
app.include_router(extraction.router, prefix="/api/extraction", tags=["Extraction"])
app.include_router(validation.router, prefix="/api/validation", tags=["Validation"])
app.include_router(review.router, prefix="/api/review", tags=["Review"])
app.include_router(research.router, prefix="/api/research", tags=["Research"])
app.include_router(exports.router, prefix="/api/exports", tags=["Exports"])
app.include_router(auth.router, prefix="/api/auth", tags=["Authentication"])
app.include_router(conversations.router, prefix="/api/conversations", tags=["Conversations"])


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "service": "DocuMind-AI"}
