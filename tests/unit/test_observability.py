"""Unit tests for structured JSON logging, intent/outcome tracking, and PII redaction."""

import io
import json
import logging

from app.observability import JsonFormatter, log_intent_outcome, redact_pii
from app.tools import (
    analyze_dependency_graph,
    build_learning_timeline,
    render_mermaid_graph,
)


def _capture_tool_logs() -> tuple[io.StringIO, logging.Handler, logging.Logger]:
    buf = io.StringIO()
    handler = logging.StreamHandler(buf)
    handler.setFormatter(JsonFormatter())
    logger = logging.getLogger("learning_path_agent.tools")
    logger.addHandler(handler)
    return buf, handler, logger


def test_redact_pii_scrubs_strings_and_nested_dicts() -> None:
    payload = {
        "note": (
            "Contact alice@example.com or 415-555-0199, SSN 123-45-6789, "
            "Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.abc.def"
        ),
        "api_key": "super-secret-value",
        "nested": ["AIzaSyD-1234567890abcdefghijklmnopqrs"],
    }
    redacted = redact_pii(payload)
    assert "[REDACTED_EMAIL]" in redacted["note"]
    assert "alice@example.com" not in redacted["note"]
    assert "[REDACTED_PHONE]" in redacted["note"]
    assert "415-555-0199" not in redacted["note"]
    assert "[REDACTED_SSN]" in redacted["note"]
    assert "123-45-6789" not in redacted["note"]
    assert "[REDACTED_SECRET]" in redacted["note"]
    assert redacted["api_key"] == "[REDACTED_SECRET]"
    assert redacted["nested"] == ["[REDACTED_SECRET]"]


def test_json_formatter_emits_valid_json_with_redaction() -> None:
    buf = io.StringIO()
    handler = logging.StreamHandler(buf)
    handler.setFormatter(JsonFormatter())
    logger = logging.getLogger("test.structured")
    logger.handlers.clear()
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False

    log_intent_outcome(
        logger,
        event="tool_execution",
        intent="parse_plan",
        outcome="ok",
        duration_ms=12.345,
        details={"contact": "bob@company.org", "module_count": 3},
    )

    record = json.loads(buf.getvalue().strip())
    assert record["severity"] == "INFO"
    assert record["event"] == "tool_execution"
    assert record["intent"] == "parse_plan"
    assert record["outcome"] == "ok"
    assert record["duration_ms"] == 12.35
    assert record["details"]["contact"] == "[REDACTED_EMAIL]"
    assert record["details"]["module_count"] == 3


def test_tools_emit_intent_and_outcome_logs() -> None:
    buf, handler, logger = _capture_tool_logs()
    try:
        mods = [
            {"id": "a", "title": "Setup for alice@example.com", "duration_hours": 2, "depends_on": []},
            {"id": "b", "title": "Build", "duration_hours": 3, "depends_on": ["a"]},
        ]
        assert analyze_dependency_graph(mods)["status"] == "ok"
        assert build_learning_timeline(mods, hours_per_period=2)["status"] == "ok"
        assert render_mermaid_graph(mods, critical_path=["a", "b"])["status"] == "ok"
        assert build_learning_timeline(mods, hours_per_period=-1)["error_type"] == "invalid_budget"
    finally:
        logger.removeHandler(handler)

    lines = [json.loads(line) for line in buf.getvalue().strip().splitlines() if line.strip()]
    intents_outcomes = [(r["intent"], r["outcome"]) for r in lines]
    assert ("analyze_dependency_graph", "ok") in intents_outcomes
    assert ("build_learning_timeline", "ok") in intents_outcomes
    assert ("render_mermaid_graph", "ok") in intents_outcomes
    assert ("build_learning_timeline", "error") in intents_outcomes
    # Ensure raw email never appears in emitted logs
    assert "alice@example.com" not in buf.getvalue()
