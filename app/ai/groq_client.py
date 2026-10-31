"""Groq API client for LLM interactions."""
import re
import asyncio

from groq import Groq
from loguru import logger


_MAX_DIAGNOSTIC_LENGTH = 240
_SECRET_PATTERNS = (
    re.compile(r"(?i)(authorization\s*[:=]\s*bearer\s+)[^\s,;]+"),
    re.compile(r"\bgsk_[A-Za-z0-9_-]{8,}\b"),
    re.compile(r"(?i)((?:api[_ -]?key|token|secret)\s*[:=]\s*)[^\s,;]+"),
)


def _safe_diagnostic_text(
    value, *, limit: int = _MAX_DIAGNOSTIC_LENGTH, secrets: tuple[str, ...] = ()
) -> str:
    """Bound and redact provider diagnostics before they reach application logs."""
    if not isinstance(value, str):
        return ""
    text = " ".join(value.split())
    for pattern in _SECRET_PATTERNS:
        replacement = r"\1[REDACTED]" if pattern.groups else "[REDACTED]"
        text = pattern.sub(replacement, text)
    for secret in secrets:
        if secret:
            text = re.sub(re.escape(secret), "[REDACTED]", text, flags=re.IGNORECASE)
    return text[:limit]


def _error_diagnostics(
    error: Exception, model: str, *, api_key: str = ""
) -> dict[str, object]:
    """Extract only bounded status, provider error, request ID, and model data."""
    body = getattr(error, "body", None)
    provider_error = body.get("error") if isinstance(body, dict) else None
    if isinstance(provider_error, dict):
        message = provider_error.get("message")
        code = provider_error.get("code")
    else:
        message = None
        code = None

    if not isinstance(message, str):
        message = getattr(error, "message", "")
    if not isinstance(code, (str, int)):
        code = getattr(error, "code", None)

    response = getattr(error, "response", None)
    headers = getattr(response, "headers", None)
    request_id = getattr(error, "request_id", None)
    if not request_id and headers is not None:
        request_id = headers.get("x-request-id")
    if not isinstance(request_id, str) or not re.fullmatch(r"[A-Za-z0-9._:-]{1,128}", request_id):
        request_id = "unavailable"

    status = getattr(error, "status_code", None)
    if type(status) is not int:
        status = "unavailable"
    safe_code = _safe_diagnostic_text(str(code)) if code is not None else "unavailable"
    return {
        "status": status,
        "code": safe_code or "unavailable",
        "request_id": request_id,
        "model": _safe_diagnostic_text(model, limit=100) or "unavailable",
        "message": _safe_diagnostic_text(message, secrets=(api_key,)) or "unavailable",
    }


class GroqClient:
    """Client for interacting with the Groq API."""

    def __init__(self, api_key: str, model: str):
        self.client = Groq(api_key=api_key)
        self.model = model

    async def complete(
        self,
        prompt: str,
        system_prompt: str = "",
        temperature: float = 0.1,
        max_tokens: int = 4096,
    ) -> str:
        """Send a completion request to Groq.

        Args:
            prompt: The user prompt.
            system_prompt: Optional system prompt.
            temperature: Sampling temperature.
            max_tokens: Maximum tokens in response.

        Returns:
            The LLM response text.
        """
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temperature,
                max_completion_tokens=max_tokens,
            )
            result = response.choices[0].message.content
            logger.debug(f"Groq response: {len(result)} chars")
            return result
        except Exception as e:
            details = _error_diagnostics(e, self.model, api_key=self.client.api_key)
            logger.warning(
                "Groq API request failed ({}): status={} code={} request_id={} model={} message={}",
                type(e).__name__, details["status"], details["code"],
                details["request_id"], details["model"], details["message"],
            )
            raise

    async def complete_stream(
        self,
        prompt: str,
        system_prompt: str = "",
        temperature: float = 0.1,
        max_tokens: int = 4096,
    ) -> str:
        """Collect provider-streamed text without exposing unvalidated partial output.

        Generation remains buffered inside the backend so the RAG citation and
        authorization guards can run before any answer text reaches a client.
        """
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        def collect() -> str:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temperature,
                max_completion_tokens=max_tokens,
                stream=True,
            )
            pieces = []
            for chunk in response:
                choices = getattr(chunk, "choices", None) or []
                if not choices:
                    continue
                delta = getattr(choices[0], "delta", None)
                value = getattr(delta, "content", None) if delta is not None else None
                if isinstance(value, str) and value:
                    pieces.append(value)
            return "".join(pieces)

        try:
            result = await asyncio.to_thread(collect)
            if not result:
                raise ValueError("Streaming provider returned no answer text.")
            logger.debug("Groq streamed response: {} chars", len(result))
            return result
        except Exception as e:
            details = _error_diagnostics(e, self.model, api_key=self.client.api_key)
            logger.warning(
                "Groq streaming request failed ({}): status={} code={} request_id={} model={} message={}",
                type(e).__name__, details["status"], details["code"],
                details["request_id"], details["model"], details["message"],
            )
            raise

    async def complete_json(
        self,
        prompt: str,
        system_prompt: str = "",
        temperature: float = 0.0,
    ) -> str:
        """Send a completion request expecting JSON output."""
        json_system = (
            system_prompt
            + "\n\nYou MUST respond with valid JSON only. No additional text."
        )
        return await self.complete(
            prompt=prompt,
            system_prompt=json_system,
            temperature=temperature,
        )
