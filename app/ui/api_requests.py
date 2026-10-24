"""Timeout policy and actionable diagnostics for Streamlit API calls."""
import json
import time

import requests
from loguru import logger
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class APIRequestSettings(BaseSettings):
    """Load only UI request timeout settings, without loading AI credentials."""

    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    API_CONNECT_TIMEOUT_SECONDS: float = Field(default=5.0, gt=0, le=60)
    API_UPLOAD_READ_TIMEOUT_SECONDS: float = Field(default=180.0, gt=0, le=600)
    API_RESEARCH_READ_TIMEOUT_SECONDS: float = Field(default=90.0, gt=0, le=300)
    API_SUMMARIZE_READ_TIMEOUT_SECONDS: float = Field(default=120.0, gt=0, le=300)

    @field_validator(
        "API_CONNECT_TIMEOUT_SECONDS", "API_UPLOAD_READ_TIMEOUT_SECONDS",
        "API_RESEARCH_READ_TIMEOUT_SECONDS", "API_SUMMARIZE_READ_TIMEOUT_SECONDS",
        mode="before",
    )
    @classmethod
    def validate_timeout_seconds(cls, value):
        if isinstance(value, bool):
            raise ValueError("timeout values must be positive finite numbers")
        parsed = float(value)
        if not 0 < parsed < float("inf"):
            raise ValueError("timeout values must be positive finite numbers")
        return parsed

settings = APIRequestSettings()


def request_timeout(operation: str) -> tuple[float, float]:
    """Return (connect, read) timeouts for a supported UI operation."""
    read_timeouts = {
        "list_documents": 10.0,
        "research_status": 10.0,
        "upload": settings.API_UPLOAD_READ_TIMEOUT_SECONDS,
        "research": settings.API_RESEARCH_READ_TIMEOUT_SECONDS,
        "summarize": settings.API_SUMMARIZE_READ_TIMEOUT_SECONDS,
    }
    if operation not in read_timeouts:
        raise ValueError(f"Unknown API operation: {operation}")
    return settings.API_CONNECT_TIMEOUT_SECONDS, read_timeouts[operation]


def api_request(method: str, url: str, operation: str, **kwargs):
    """Send one non-retried API request with configured limits and safe timing logs."""
    started = time.perf_counter()
    try:
        response = getattr(requests, method.lower())(
            url, timeout=request_timeout(operation), **kwargs
        )
    except requests.RequestException as exc:
        logger.warning(json.dumps({
            "event": "ui_api_request_failed", "operation": operation,
            "method": method.upper(),
            "elapsed_ms": round((time.perf_counter() - started) * 1000, 2),
            "failure_category": type(exc).__name__,
        }, sort_keys=True, separators=(",", ":")))
        raise
    logger.info(json.dumps({
        "event": "ui_api_request_complete", "operation": operation,
        "method": method.upper(),
        "elapsed_ms": round((time.perf_counter() - started) * 1000, 2),
        "http_status": response.status_code,
        "failure_category": "http_error" if response.status_code >= 400 else None,
    }, sort_keys=True, separators=(",", ":")))
    return response


def request_error_message(operation: str, error: requests.RequestException) -> str:
    """Describe request failures without implying a timed-out server stopped."""
    label = {
        "upload": "Upload", "research": "Research", "summarize": "Summary",
        "list_documents": "Document list request",
        "research_status": "Index status request",
    }.get(
        operation, "API request"
    )
    if isinstance(error, requests.ConnectTimeout):
        return (
            f"Could not establish a connection to the DocuMind backend for {label.lower()} "
            "within the configured connection limit. Check that the API server is reachable."
        )
    if isinstance(error, requests.ReadTimeout):
        if operation == "upload":
            return (
                f"{label} response timed out. The backend may still be processing and may have "
                "saved this document. Refresh the document list and check its status before "
                "trying again; do not re-upload until you have checked."
            )
        return (
            f"{label} response timed out. The backend may still be working, or may already have "
            "completed the request. Check the current result/state before submitting it again."
        )
    if isinstance(error, requests.Timeout):
        return (
            f"{label} request timed out. The backend may still be processing the operation; "
            "check its current state before submitting again."
        )
    if isinstance(error, requests.ConnectionError):
        return (
            f"Could not connect to the DocuMind backend for {label.lower()}. Check that the API "
            "server is running and reachable, then retry."
        )
    if isinstance(error, requests.HTTPError):
        response = error.response
        status = response.status_code if response is not None else "unknown"
        return f"{label} received an HTTP error ({status}). Review the server response and try again if appropriate."
    return f"{label} request failed ({type(error).__name__}). Check the backend logs and retry if appropriate."
