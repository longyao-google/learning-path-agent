"""Unit tests for the human-in-the-loop request_plan_approval gate."""

import io
import json
import logging
from types import SimpleNamespace

from app.agent import root_agent
from app.observability import JsonFormatter
from app.tools import request_plan_approval


class _FakeToolContext:
    def __init__(self, confirmation=None) -> None:
        self.tool_confirmation = confirmation
        self.requested = []

    def request_confirmation(self, *, hint: str, payload: dict) -> None:
        self.requested.append({"hint": hint, "payload": payload})


def test_request_plan_approval_registered_on_agent() -> None:
    assert request_plan_approval in root_agent.tools


def test_request_plan_approval_pauses_when_unconfirmed() -> None:
    ctx = _FakeToolContext(confirmation=None)
    buf = io.StringIO()
    handler = logging.StreamHandler(buf)
    handler.setFormatter(JsonFormatter())
    logger = logging.getLogger("learning_path_agent.tools")
    logger.addHandler(handler)
    try:
        res = request_plan_approval(
            summary="Break cycle A -> B -> A by dropping B -> A",
            proposed_assumptions=["Remove dependency A depends_on B"],
            tool_context=ctx,
        )
    finally:
        logger.removeHandler(handler)

    assert res["status"] == "pending_approval"
    assert len(ctx.requested) == 1
    assert "Break cycle" in ctx.requested[0]["hint"]
    log_entry = json.loads(buf.getvalue().strip())
    assert log_entry["intent"] == "request_plan_approval"
    assert log_entry["outcome"] == "pending_approval"


def test_request_plan_approval_approved() -> None:
    ctx = _FakeToolContext(confirmation=SimpleNamespace(confirmed=True, payload={"ok": True}))
    res = request_plan_approval(
        summary="Use 2h default for missing durations",
        proposed_assumptions=["Service Mesh Deep Dive = 2h"],
        tool_context=ctx,
    )
    assert res["status"] == "approved"
    assert res["payload"] == {"ok": True}
    assert ctx.requested == []


def test_request_plan_approval_rejected() -> None:
    ctx = _FakeToolContext(
        confirmation=SimpleNamespace(confirmed=False, payload={"note": "Use 4h instead"})
    )
    res = request_plan_approval(
        summary="Use 2h default for missing durations",
        proposed_assumptions=["Service Mesh Deep Dive = 2h"],
        tool_context=ctx,
    )
    assert res["status"] == "rejected"
    assert res["payload"] == {"note": "Use 4h instead"}


def test_request_plan_approval_invalid_summary() -> None:
    res = request_plan_approval(summary="   ", proposed_assumptions=[])
    assert res["status"] == "error"
    assert res["error_type"] == "invalid_input"
