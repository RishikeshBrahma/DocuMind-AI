"""Request-scoped observability context shared across async RAG stages."""
from contextvars import ContextVar


_request_id: ContextVar[str | None] = ContextVar("request_id", default=None)
_build_id: ContextVar[str | None] = ContextVar("index_build_id", default=None)


def set_request_id(value: str):
    """Set the current request ID and return the token needed to restore it."""
    return _request_id.set(value)


def reset_request_id(token) -> None:
    """Restore the request ID that was active before this request."""
    _request_id.reset(token)


def get_request_id() -> str | None:
    """Return the current request ID, if this work belongs to an API request."""
    return _request_id.get()


def set_build_id(value: str):
    """Set the current index-build ID and return its reset token."""
    return _build_id.set(value)


def reset_build_id(token) -> None:
    """Restore the prior index-build ID."""
    _build_id.reset(token)


def get_build_id() -> str | None:
    """Return the active index-build ID, when one is running."""
    return _build_id.get()
