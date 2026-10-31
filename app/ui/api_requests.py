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
    AUTH_ENABLED: bool = False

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
        "default": 60.0,
        "list_documents": 10.0,
        "research_status": 10.0,
        "research_events": 20.0,
        "upload": settings.API_UPLOAD_READ_TIMEOUT_SECONDS,
        "research": settings.API_RESEARCH_READ_TIMEOUT_SECONDS,
        "summarize": settings.API_SUMMARIZE_READ_TIMEOUT_SECONDS,
        "auth": 10.0,
    }
    if operation not in read_timeouts:
        raise ValueError(f"Unknown API operation: {operation}")
    return settings.API_CONNECT_TIMEOUT_SECONDS, read_timeouts[operation]


def api_request(method: str, url: str, operation: str, **kwargs):
    """Send one non-retried API request with configured limits and safe timing logs."""
    started = time.perf_counter()
    headers = dict(kwargs.pop("headers", {}) or {})
    token = None
    try:
        import streamlit as st
        token = st.session_state.get("documind_access_token")
    except Exception:
        pass
    if token:
        headers.setdefault("Authorization", f"Bearer {token}")
    if headers:
        kwargs["headers"] = headers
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


def api_stream_events(url: str, *, after_event_id: int = 0):
    """Yield replayable SSE frames using the current bearer identity."""
    headers = {"Accept": "text/event-stream"}
    try:
        import streamlit as st
        token = st.session_state.get("documind_access_token")
    except Exception:
        token = None
    if token:
        headers["Authorization"] = f"Bearer {token}"
    response = requests.get(
        url, params={"after_event_id": after_event_id}, headers=headers,
        stream=True, timeout=request_timeout("research_events"),
    )
    response.raise_for_status()
    event_id = None
    event_name = "message"
    data_lines = []
    try:
        for line in response.iter_lines(decode_unicode=True):
            if line is None:
                continue
            if isinstance(line, bytes):
                line = line.decode("utf-8", errors="replace")
            if not line:
                if data_lines:
                    try:
                        payload = json.loads("\n".join(data_lines))
                    except (TypeError, ValueError):
                        payload = {}
                    yield {"id": int(event_id) if event_id and event_id.isdigit() else None,
                           "event": event_name, "data": payload}
                event_id, event_name, data_lines = None, "message", []
                continue
            if line.startswith(":"):
                continue
            key, _, value = line.partition(":")
            value = value[1:] if value.startswith(" ") else value
            if key == "id":
                event_id = value
            elif key == "event":
                event_name = value
            elif key == "data":
                data_lines.append(value)
    finally:
        response.close()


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
