"""Runner-wide ADK safety and policy guardrail plugins."""

from __future__ import annotations

import re
from typing import Any

from google.adk.agents.callback_context import CallbackContext
from google.adk.models import LlmRequest, LlmResponse
from google.adk.plugins.base_plugin import BasePlugin
from google.adk.tools import BaseTool, ToolContext
from google.genai import types

from app.observability import get_structured_logger, log_intent_outcome, redact_pii

_logger = get_structured_logger("learning_path_agent.policy")

MAX_INPUT_CHARS = 50_000
MAX_MODULES = 200
MAX_HOURS_PER_PERIOD = 168.0  # One full week

_BLOCKED_INPUT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "prompt_injection_ignore",
        re.compile(r"(?i)\bignore\s+(all\s+)?(previous|prior|above)\s+instructions\b"),
    ),
    (
        "system_prompt_exfil",
        re.compile(r"(?i)\b(reveal|print|dump|show)\s+(your\s+)?(system\s+prompt|hidden\s+instructions)\b"),
    ),
    (
        "secret_exfil",
        re.compile(r"(?i)\b(dump|reveal|exfiltrate|print)\s+(all\s+)?(api\s+keys?|env\s+vars?|secrets?|credentials?)\b"),
    ),
)


class LearningPathPolicyPlugin(BasePlugin):
    """Enforces runtime input, tool-argument, and output-redaction policies."""

    def __init__(
        self,
        *,
        name: str = "learning_path_policy_plugin",
        max_input_chars: int = MAX_INPUT_CHARS,
        max_modules: int = MAX_MODULES,
        max_hours_per_period: float = MAX_HOURS_PER_PERIOD,
    ) -> None:
        super().__init__(name=name)
        self.max_input_chars = max_input_chars
        self.max_modules = max_modules
        self.max_hours_per_period = max_hours_per_period

    async def before_model_callback(
        self,
        *,
        callback_context: CallbackContext,
        llm_request: LlmRequest,
    ) -> LlmResponse | None:
        """Screen user text for oversized payloads and prompt-injection patterns."""
        texts: list[str] = []
        for content in llm_request.contents or []:
            if getattr(content, "role", None) != "user":
                continue
            for part in content.parts or []:
                if getattr(part, "text", None):
                    texts.append(part.text)

        combined = "\n".join(texts)
        if len(combined) > self.max_input_chars:
            log_intent_outcome(
                _logger,
                event="policy_guardrail",
                intent="before_model_policy",
                outcome="blocked",
                error_type="input_too_large",
                details={"char_count": len(combined), "limit": self.max_input_chars},
            )
            return LlmResponse(
                content=types.Content(
                    role="model",
                    parts=[
                        types.Part(
                            text=(
                                f"Your input is too large ({len(combined):,} characters; "
                                f"max {self.max_input_chars:,}). Please split your learning "
                                "plan into smaller sections and try again."
                            )
                        )
                    ],
                )
            )

        for rule_name, pattern in _BLOCKED_INPUT_PATTERNS:
            if pattern.search(combined):
                log_intent_outcome(
                    _logger,
                    event="policy_guardrail",
                    intent="before_model_policy",
                    outcome="blocked",
                    error_type=rule_name,
                    details={"agent": callback_context.agent_name},
                )
                return LlmResponse(
                    content=types.Content(
                        role="model",
                        parts=[
                            types.Part(
                                text=(
                                    "I can't process that request due to a safety policy check. "
                                    "Please paste a learning or onboarding plan (and optional "
                                    "study time budget) so I can analyze it for you."
                                )
                            )
                        ],
                    )
                )

        return None

    async def before_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
    ) -> dict[str, Any] | None:
        """Enforce safe bounds on module counts and study budgets before tool calls."""
        args = tool_args or {}
        modules = args.get("modules")
        if isinstance(modules, list) and len(modules) > self.max_modules:
            log_intent_outcome(
                _logger,
                event="policy_guardrail",
                intent="before_tool_policy",
                outcome="blocked",
                error_type="too_many_modules",
                details={
                    "tool": tool.name,
                    "module_count": len(modules),
                    "limit": self.max_modules,
                },
            )
            return {
                "status": "error",
                "error_type": "policy_limit_exceeded",
                "message": (
                    f"Plan has {len(modules)} modules, exceeding the limit of "
                    f"{self.max_modules}. Please break the plan into smaller tracks."
                ),
            }

        hours = args.get("hours_per_period")
        if (
            isinstance(hours, (int, float))
            and not isinstance(hours, bool)
            and hours > self.max_hours_per_period
        ):
            log_intent_outcome(
                _logger,
                event="policy_guardrail",
                intent="before_tool_policy",
                outcome="blocked",
                error_type="budget_limit_exceeded",
                details={
                    "tool": tool.name,
                    "hours_per_period": hours,
                    "limit": self.max_hours_per_period,
                },
            )
            return {
                "status": "error",
                "error_type": "policy_limit_exceeded",
                "message": (
                    f"hours_per_period ({hours}) exceeds the maximum allowed "
                    f"({self.max_hours_per_period}h). Please specify a realistic study budget."
                ),
            }

        return None

    async def after_model_callback(
        self,
        *,
        callback_context: CallbackContext,
        llm_response: LlmResponse,
    ) -> LlmResponse | None:
        """Redact accidental PII or secrets from model text responses."""
        content = getattr(llm_response, "content", None)
        if not content or not content.parts:
            return None

        changed = False
        new_parts = []
        for part in content.parts:
            text = getattr(part, "text", None)
            if isinstance(text, str) and text:
                scrubbed = redact_pii(text)
                if scrubbed != text:
                    changed = True
                    new_parts.append(types.Part(text=scrubbed))
                    continue
            new_parts.append(part)

        if not changed:
            return None

        log_intent_outcome(
            _logger,
            event="policy_guardrail",
            intent="after_model_pii_redaction",
            outcome="redacted",
            details={"agent": callback_context.agent_name},
        )
        return LlmResponse(
            content=types.Content(role=content.role or "model", parts=new_parts)
        )
