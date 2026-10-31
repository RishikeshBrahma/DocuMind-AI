"""DocuMind-AI FastAPI launcher.

The public web app is the Next.js project in ``web/``. This launcher only starts
the Python AI service that the Next.js app calls for PDF processing, RAG
retrieval, structured extraction, and paper generation.
"""
import uvicorn

from app.config import settings


def start_api():
    """Start the FastAPI AI backend server on the configured host/port."""
    uvicorn.run(
        "app.main:app",
        host=settings.API_HOST,
        port=settings.API_PORT,
        reload=settings.ENVIRONMENT.casefold() == "development",
        workers=settings.API_WORKERS,
    )


if __name__ == "__main__":
    start_api()
