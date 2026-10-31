"""Streamlit presentation regressions for research summaries and chat answers."""
from pathlib import Path

from streamlit.testing.v1 import AppTest



ROOT = Path(__file__).resolve().parents[1]
CHAT_PAGE = ROOT / "app" / "ui" / "pages" / "3_Research_Chat.py"


class JsonResponse:
    def __init__(self, data, status_code=200):
        self._data = data
        self.status_code = status_code
        self.ok = status_code < 400
        self.text = ""

    def json(self):
        return self._data


def _citation(document_id, filename, page, snippet):
    return {
        "document_id": document_id,
        "document_name": filename,
        "page_number": page,
        "text_snippet": snippet,
        "relevance_score": 0.8,
    }


def _mock_chat_api(monkeypatch, summary_data, answer_data=None):
    docs = [{"id": 11, "filename": "trial_a.pdf", "status": "completed", "page_count": 2}]
    monkeypatch.setattr(
        "requests.get",
        lambda *args, **kwargs: JsonResponse({"documents": docs}),
    )
    posted = []

    def post(url, **kwargs):
        posted.append((url, kwargs))
        if url.endswith("/research/summarize"):
            return JsonResponse(summary_data)
        if url.endswith("/research/ask/jobs"):
            return JsonResponse({"job_id": "job-1", "status": "pending", "coalesced": False}, status_code=202)
        raise AssertionError(f"Unexpected API request: {url}")

    def get(url, **kwargs):
        if url.endswith("/documents/"):
            return JsonResponse({"documents": docs})
        if url.endswith("/research/jobs"):
            return JsonResponse({"jobs": []})
        if url.endswith("/research/jobs/job-1"):
            return JsonResponse({"status": "completed", "result": answer_data or {
                "answer": "The trial reports an outcome [trial_a.pdf, Page 2].",
                "summary": "The trial reports an outcome.",
                "citations": [_citation(11, "trial_a.pdf", 2, "Outcome was reported.")],
                "confidence": 0.8,
                "trace_id": "trace-1",
            }})
        raise AssertionError(f"Unexpected API request: {url}")

    monkeypatch.setattr("requests.post", post)
    monkeypatch.setattr("requests.get", get)
    monkeypatch.setattr("app.ui.api_requests.api_stream_events", lambda *args, **kwargs: iter([]))
    return posted


def _single_summary():
    return {
        "document_ids": [11],
        "summaries": {
            "11": {
                "document_id": 11,
                "filename": "trial_a.pdf",
                "overview": "Overview grounded on page one [Doc 11, Page 1].",
                "key_findings": ["Finding grounded on page two [Doc 11, Page 2]."],
                "limitations": "Not reported.",
                "citations": [
                    _citation(11, "trial_a.pdf", 1, "Abstract and purpose."),
                    _citation(11, "trial_a.pdf", 2, "Reported study finding."),
                ],
            }
        },
        "cross_document_synthesis": None,
        "agreements": [],
        "disagreements": [],
    }


def test_summary_action_is_separate_from_chat_and_chat_reruns_do_not_duplicate_turn(monkeypatch):
    posted = _mock_chat_api(monkeypatch, _single_summary())
    app = AppTest.from_file(str(CHAT_PAGE)).run()
    assert not app.exception

    summarize = next(button for button in app.button if button.label == "📑 Summarize Selected")
    app = summarize.click().run()
    assert not app.exception
    assert len(app.session_state["summary_reports"]) == 1
    assert app.session_state["messages"] == []
    assert any("Document summaries" in item.value for item in app.markdown)
    rendered_text = "\n".join(str(item.value) for item in app.markdown)
    assert rendered_text.count("Overview grounded on page one") == 1
    assert "Overview grounded on page one [trial_a.pdf, Page 1]." in rendered_text
    assert "Finding grounded on page two [trial_a.pdf, Page 2]." in rendered_text
    assert "[Doc 11, Page 1]" not in rendered_text
    assert any(expander.label == "📚 Sources & evidence (2 citations)" for expander in app.expander)
    assert sum("trial_a.pdf · Page 1" in str(item.value) for item in app.markdown) == 1
    assert sum("trial_a.pdf · Page 2" in str(item.value) for item in app.markdown) == 1
    assert any("Abstract and purpose." in str(item.value) for item in app.caption)

    app.chat_input[0].set_value("Summarize the reported outcome.").run()
    assert not app.exception
    assert [message["role"] for message in app.session_state["messages"]] == ["user", "assistant"]
    assert app.session_state["messages"][0]["content"] == "Summarize the reported outcome."
    assert "The trial reports an outcome" in app.session_state["messages"][1]["content"]
    assert len(app.session_state["summary_reports"]) == 1
    assert any(expander.label == "📚 Sources & evidence (1 citation)" for expander in app.expander)

    post_count = len(posted)
    app.run()
    assert not app.exception
    assert len(app.session_state["messages"]) == 2
    assert len(app.session_state["summary_reports"]) == 1
    assert len(posted) == post_count


def test_legacy_summary_message_moves_to_summary_panel_once(monkeypatch):
    _mock_chat_api(monkeypatch, _single_summary())
    app = AppTest.from_file(str(CHAT_PAGE))
    app.session_state["messages"] = [{
        "role": "assistant",
        "content": "### 📑 Summary of trial_a.pdf\n\n**Overview:** Legacy overview.",
        "summary": "Legacy overview.",
        "citations": [_citation(11, "trial_a.pdf", 1, "Legacy evidence.")],
    }]

    app.run()
    assert not app.exception
    assert app.session_state["messages"] == []
    assert len(app.session_state["summary_reports"]) == 1
    rendered_text = "\n".join(str(item.value) for item in app.markdown)
    assert rendered_text.count("Legacy overview.") == 1

    app.run()
    assert not app.exception
    assert len(app.session_state["summary_reports"]) == 1
    assert app.session_state["messages"] == []


def test_multiple_document_summary_preserves_document_identity_and_sources():
    report = {
        "document_ids": [11, 22],
        "data": {
            "document_ids": [11, 22],
            "cross_document_synthesis": "Two separate study findings [Doc 11, Page 1] and [Doc 22, Page 4].",
            "agreements": [],
            "disagreements": [],
            "summaries": {
                "11": {
                    "document_id": 11,
                    "filename": "trial_a.pdf",
                    "overview": "Trial A overview [Doc 11, Page 1].",
                    "key_findings": ["Trial A finding [Doc 11, Page 1]."],
                    "limitations": "Not reported.",
                    "citations": [_citation(11, "trial_a.pdf", 1, "Trial A evidence.")],
                },
                "22": {
                    "document_id": 22,
                    "filename": "trial_b.pdf",
                    "overview": "Trial B overview [Doc 22, Page 4].",
                    "key_findings": ["Trial B finding [Doc 22, Page 4]."],
                    "limitations": "Not reported.",
                    "citations": [_citation(22, "trial_b.pdf", 4, "Trial B evidence.")],
                },
            },
        },
    }
    at = AppTest.from_string(
        "from app.ui.components.research_chat import render_document_summary\n"
        f"report = {report!r}\n"
        "render_document_summary(report)"
    ).run()
    assert not at.exception
    rendered_text = "\n".join(str(item.value) for item in at.markdown)
    assert "trial_a.pdf" in rendered_text
    assert "trial_b.pdf" in rendered_text
    assert "[trial_a.pdf, Page 1]" in rendered_text
    assert "[trial_b.pdf, Page 4]" in rendered_text
    assert "[Doc 11, Page 1]" not in rendered_text
    assert "[Doc 22, Page 4]" not in rendered_text
    assert any(expander.label == "📚 Sources & evidence (2 citations)" for expander in at.expander)


def test_source_count_matches_rendered_valid_references_and_invalid_metadata_is_explained():
    citations = [
        _citation(11, "trial_a.pdf", 2, "Valid source excerpt."),
        _citation(11, "trial_a.pdf", 2, "Duplicate source excerpt."),
        {"document_id": 11, "document_name": "trial_a.pdf", "text_snippet": "Page missing."},
        _citation(11, "trial_a.pdf", 0, "Invalid page."),
    ]
    at = AppTest.from_string(
        "from app.ui.components.research_chat import render_source_evidence\n"
        f"citations = {citations!r}\n"
        "render_source_evidence(citations)"
    ).run()
    assert not at.exception
    assert len(at.expander) == 1
    assert at.expander[0].label == "📚 Sources & evidence (1 citation)"
    rendered_text = "\n".join(str(item.value) for item in at.markdown)
    assert rendered_text.count("trial_a.pdf · Page 2") == 1
    assert "[1]" not in rendered_text
    assert any("2 citation entries were omitted" in str(item.value) for item in at.caption)


def test_empty_citations_do_not_render_placeholder_numbering():
    at = AppTest.from_string(
        "from app.ui.components.research_chat import render_source_evidence\n"
        "render_source_evidence([])"
    ).run()
    assert not at.exception
    assert not at.expander
    assert at.caption[0].value == "No validated source references were returned."
    assert not any("[1]" in str(item.value) for item in at.markdown)


def test_missing_filename_uses_known_document_and_missing_page_is_not_fabricated():
    citations = [
        {"document_id": 11, "page_number": 1, "text_snippet": "Filename resolved from scope."},
        {"document_id": 11, "document_name": "trial_a.pdf", "text_snippet": "No page."},
    ]
    documents = [{"id": 11, "filename": "trial_a.pdf"}]
    at = AppTest.from_string(
        "from app.ui.components.research_chat import render_source_evidence\n"
        f"citations = {citations!r}\n"
        f"documents = {documents!r}\n"
        "render_source_evidence(citations, documents)"
    ).run()
    assert not at.exception
    assert at.expander[0].label == "📚 Sources & evidence (1 citation)"
    assert any("trial_a.pdf · Page 1" in str(item.value) for item in at.markdown)
    assert any("1 citation entry was omitted" in str(item.value) for item in at.caption)

    unknown_file = AppTest.from_string(
        "from app.ui.components.research_chat import render_source_evidence\n"
        f"citations = {[{'document_id': 99, 'page_number': 4, 'text_snippet': 'Evidence with no filename'}]!r}\n"
        "render_source_evidence(citations)"
    ).run()
    assert not unknown_file.exception
    assert unknown_file.expander[0].label == "📚 Sources & evidence (1 citation)"
    assert any("Filename unavailable · Page 4" in str(item.value) for item in unknown_file.markdown)

