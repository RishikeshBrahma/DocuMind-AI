"""Headless regressions for authorized comparison selectors and history UI."""
from pathlib import Path

from streamlit.testing.v1 import AppTest


ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "app" / "ui" / "pages" / "4_Paper_Comparison.py"


class JsonResponse:
    def __init__(self, data, status_code=200):
        self._data = data
        self.status_code = status_code

    def json(self):
        return self._data


def test_comparison_page_lists_authorized_documents_and_version_choices(monkeypatch):
    documents = [
        {"id": 11, "filename": "report.pdf", "status": "completed", "version_number": 2,
         "logical_document_id": "report-family", "is_current": True},
        {"id": 10, "filename": "report.pdf", "status": "completed", "version_number": 1,
         "logical_document_id": "report-family", "is_current": False},
        {"id": 22, "filename": "other.pdf", "status": "completed", "version_number": 1,
         "logical_document_id": "other-family", "is_current": True},
    ]

    def fake_request(method, url, _operation, **_kwargs):
        if url.endswith("/documents/"):
            return JsonResponse({"documents": documents})
        if url.endswith("/documents/11/versions"):
            return JsonResponse({"versions": [
                {"id": 10, "version_number": 1, "filename": "report.pdf", "created_at": "2026-01-01", "status": "completed", "is_current": False},
                {"id": 11, "version_number": 2, "filename": "report.pdf", "created_at": "2026-02-01", "status": "completed", "is_current": True},
            ]})
        if url.endswith("/research/comparisons?limit=50"):
            return JsonResponse({"comparisons": []})
        raise AssertionError(f"Unexpected {method} request: {url}")

    monkeypatch.setattr("app.ui.auth.require_sign_in", lambda: True)
    monkeypatch.setattr("app.ui.api_requests.api_request", fake_request)
    app = AppTest.from_file(str(PAGE)).run(timeout=15)
    assert not app.exception
    assert app.segmented_control[0].value == "Compare documents"
    assert len(app.multiselect) == 2

    app = app.segmented_control[0].set_value("Compare versions").run(timeout=15)
    assert not app.exception
    assert len(app.selectbox) == 3
    assert [item.value for item in app.selectbox[1:]] == [10, 11]
