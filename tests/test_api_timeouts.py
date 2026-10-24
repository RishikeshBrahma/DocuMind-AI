"""Offline coverage for Streamlit API timeout policy and error messages."""
import requests
import pytest
import time

from app.ui.api_requests import (
    APIRequestSettings, api_request, request_error_message, request_timeout, settings,
)


def test_timeout_policy_uses_separate_configured_connection_and_read_limits(monkeypatch):
    monkeypatch.setattr(settings, "API_CONNECT_TIMEOUT_SECONDS", 3.5)
    monkeypatch.setattr(settings, "API_UPLOAD_READ_TIMEOUT_SECONDS", 181.0)
    monkeypatch.setattr(settings, "API_RESEARCH_READ_TIMEOUT_SECONDS", 92.0)
    monkeypatch.setattr(settings, "API_SUMMARIZE_READ_TIMEOUT_SECONDS", 121.0)

    assert request_timeout("upload") == (3.5, 181.0)
    assert request_timeout("research") == (3.5, 92.0)
    assert request_timeout("summarize") == (3.5, 121.0)


@pytest.mark.parametrize("field", [
    "API_CONNECT_TIMEOUT_SECONDS", "API_UPLOAD_READ_TIMEOUT_SECONDS",
    "API_RESEARCH_READ_TIMEOUT_SECONDS", "API_SUMMARIZE_READ_TIMEOUT_SECONDS",
])
def test_timeout_configuration_rejects_nonpositive_values(field):
    with pytest.raises(ValueError):
        APIRequestSettings(**{field: 0})


def test_timeout_message_warns_that_upload_may_still_be_processing():
    message = request_error_message("upload", requests.ReadTimeout("response stalled"))

    assert "may still be processing" in message
    assert "Refresh the document list" in message
    assert "do not re-upload" in message


def test_research_timeout_message_does_not_encourage_blind_resubmission():
    message = request_error_message("research", requests.ReadTimeout("read timed out"))

    assert "may already have completed" in message
    assert "before submitting it again" in message


def test_connection_refusal_http_error_and_other_request_failures_are_distinguished():
    connection = request_error_message("research", requests.ConnectionError("refused"))
    connect_timeout = request_error_message("research", requests.ConnectTimeout("connect timed out"))
    response = requests.Response()
    response.status_code = 503
    http = request_error_message(
        "summarize", requests.HTTPError("service unavailable", response=response)
    )
    other = request_error_message("upload", requests.RequestException("unknown"))

    assert "Could not connect" in connection
    assert "configured connection limit" in connect_timeout
    assert "HTTP error (503)" in http
    assert "request failed" in other


def test_successful_and_slow_requests_receive_the_operation_specific_timeout(monkeypatch):
    observed = []
    response = requests.Response()
    response.status_code = 200

    def delayed_success(url, **kwargs):
        observed.append(kwargs["timeout"])
        time.sleep(0.01)
        return response

    monkeypatch.setattr("requests.post", delayed_success)
    assert api_request("post", "http://localhost/api/documents/upload", "upload") is response
    assert observed == [request_timeout("upload")]


@pytest.mark.parametrize("failure", [
    requests.ConnectionError("connection refused"),
    requests.ReadTimeout("read timed out"),
])
def test_transport_failures_are_logged_and_not_retried(monkeypatch, failure):
    calls = []

    def fail_once(url, **kwargs):
        calls.append(kwargs["timeout"])
        raise failure

    monkeypatch.setattr("requests.post", fail_once)
    with pytest.raises(type(failure)):
        api_request("post", "http://localhost/api/research/ask", "research", json={"question": "q"})
    assert calls == [request_timeout("research")]


def test_http_error_response_is_returned_for_operation_specific_ui_handling(monkeypatch):
    response = requests.Response()
    response.status_code = 502
    observed = []

    def http_failure(url, **kwargs):
        observed.append(kwargs["timeout"])
        return response

    monkeypatch.setattr("requests.post", http_failure)
    returned = api_request("post", "http://localhost/api/research/summarize", "summarize")

    assert returned.status_code == 502
    assert observed == [request_timeout("summarize")]
