"""Structured JSON logging, intent/outcome tracking, and PII redaction."""

from __future__ import annotations

import json
import logging
import re
import sys
from datetime import datetime, timezone
from typing import Any

# Compiled PII/secret redaction patterns applied before log emission.
_REDACTION_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    # Bearer / OAuth tokens in Authorization-style strings
    (
        re.compile(r"(?i)\b(bearer\s+)[A-Za-z0-9\-._~+/]+=*"),
        r"\1[REDACTED_SECRET]",
    ),
    # Google API keys, GitHub tokens, common key prefixes
    (
        re.compile(r"\b(?:AIza[0-9A-Za-z\-_]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9\-_]{20,})\b"),
        "[REDACTED_SECRET]",
    ),
    # Email addresses
    (
        re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
        "[REDACTED_EMAIL]",
    ),
    # SSN-like numbers (XXX-XX-XXXX)
    (
        re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
        "[REDACTED_SSN]",
    ),
    # Phone numbers (US/international formats with separators)
    (
        re.compile(
            r"(?<!\w)(?:\+?\d{1,3}[\s.-]?)?(?:\(\d{3}\)|\d{3})[\s.-]\d{3}[\s.-]\d{4}(?!\w)"
        ),
        "[REDACTED_PHONE]",
    ),
)

_SENSITIVE_KEY_PARTS = ("token", "secret", "password", "api_key", "authorization", "cookie")


def redact_pii(value: Any) -> Any:
    """Recursively redact PII and secrets from strings, mappings, and sequences."""
    if isinstance(value, str):
        redacted = value
        for pattern, replacement in _REDACTION_RULES:
            redacted = pattern.sub(replacement, redacted)
        return redacted
    if isinstance(value, dict):
        sanitized: dict[str, Any] = {}
        for k, v in value.items():
            key_str = str(k)
            if any(part in key_str.lower() for part in _SENSITIVE_KEY_PARTS):
                sanitized[key_str] = "[REDACTED_SECRET]"
            else:
                sanitized[key_str] = redact_pii(v)
        return sanitized
    if isinstance(value, (list, tuple)):
        return [redact_pii(item) for item in value]
    return value


class JsonFormatter(logging.Formatter):
    """Emit single-line Cloud Logging-compatible JSON with PII redaction."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "severity": record.levelname,
            "logger": record.name,
            "message": redact_pii(record.getMessage()),
        }
        structured = getattr(record, "structured_fields", None)
        if isinstance(structured, dict):
            payload.update(redact_pii(structured))
        if record.exc_info:
            payload["exception"] = redact_pii(self.formatException(record.exc_info))
        return json.dumps(payload, default=str, ensure_ascii=False)


def get_structured_logger(name: str = "learning_path_agent") -> logging.Logger:
    """Return a logger configured once with the PII-redacting JsonFormatter."""
    logger = logging.getLogger(name)
    if not any(isinstance(h.formatter, JsonFormatter) for h in logger.handlers):
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(JsonFormatter())
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


def log_intent_outcome(
    logger: logging.Logger,
    *,
    event: str,
    intent: str,
    outcome: str,
    duration_ms: float | None = None,
    error_type: str | None = None,
    details: dict[str, Any] | None = None,
    level: int | None = None,
) -> None:
    """Emit a structured JSON log record capturing intent vs. outcome."""
    fields: dict[str, Any] = {
        "event": event,
        "intent": intent,
        "outcome": outcome,
    }
    if duration_ms is not None:
        fields["duration_ms"] = round(duration_ms, 2)
    if error_type:
        fields["error_type"] = error_type
    if details:
        fields["details"] = details

    log_level = level if level is not None else (
        logging.WARNING if outcome in {"error", "needs_clarification"} else logging.INFO
    )
    logger.log(
        log_level,
        f"{intent} -> {outcome}",
        extra={"structured_fields": fields},
    )
