"""DocuMind-AI FastAPI Application."""
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger

from app.api.routes import documents, extraction, validation, review, research, exports
from app.config import settings
from app.database.session import init_db


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan events."""
    logger.info("Starting DocuMind-AI...")
    await init_db()
    logger.info("Database initialized.")
    yield
    logger.info("Shutting down DocuMind-AI...")


app = FastAPI(
    title="DocuMind-AI",
    description="Intelligent Document Processing & Research Platform",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register routes
app.include_router(documents.router, prefix="/api/documents", tags=["Documents"])
app.include_router(extraction.router, prefix="/api/extraction", tags=["Extraction"])
app.include_router(validation.router, prefix="/api/validation", tags=["Validation"])
app.include_router(review.router, prefix="/api/review", tags=["Review"])
app.include_router(research.router, prefix="/api/research", tags=["Research"])
app.include_router(exports.router, prefix="/api/exports", tags=["Exports"])


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "service": "DocuMind-AI"}
