# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import time

from google.adk.agents import Agent
from google.adk.agents.callback_context import CallbackContext
from google.adk.apps import App
from google.adk.models import Gemini
from google.adk.tools.agent_tool import AgentTool
from google.adk.tools.preload_memory_tool import PreloadMemoryTool
from google.genai import types

from app.observability import get_structured_logger, log_intent_outcome
from app.safety_plugins import LearningPathPolicyPlugin
from app.tools import (
    analyze_dependency_graph,
    build_learning_timeline,
    render_mermaid_graph,
    request_plan_approval,
)

# --- Strategic Model Routing ---
# Default keeps the scaffolded model so deployments work out of the box.
# Override EXTRACTOR_MODEL / COORDINATOR_MODEL via env vars to route
# structured parsing to a lighter/faster model tier while keeping complex
# orchestration and conflict resolution on the reasoning model.
DEFAULT_MODEL = "gemini-4-hydrogen"
EXTRACTOR_MODEL = os.getenv("EXTRACTOR_MODEL", DEFAULT_MODEL)
COORDINATOR_MODEL = os.getenv("COORDINATOR_MODEL", DEFAULT_MODEL)

_logger = get_structured_logger("learning_path_agent.agent")


def select_model_for_complexity(
    *,
    module_count: int,
    has_ambiguity_or_cycle: bool = False,
) -> str:
    """Choose the extraction vs. reasoning model tier based on plan complexity."""
    if has_ambiguity_or_cycle or module_count > 10:
        selected = COORDINATOR_MODEL
        tier = "reasoning"
    else:
        selected = EXTRACTOR_MODEL
        tier = "extractor"
    log_intent_outcome(
        _logger,
        event="model_routing",
        intent="select_model_for_complexity",
        outcome="ok",
        details={
            "module_count": module_count,
            "has_ambiguity_or_cycle": has_ambiguity_or_cycle,
            "tier": tier,
            "model": selected,
        },
    )
    return selected


# --- Sub-Agent 1: Plan Parser & DAG Validator (extractor model tier) ---
plan_parser_agent = Agent(
    name="plan_parser_agent",
    description=(
        "Extracts structured learning modules, durations, and prerequisites from "
        "raw Markdown/text plans and validates the dependency graph (cycles, "
        "missing dependencies, missing durations, parallel waves, and critical path)."
    ),
    model=Gemini(
        model=EXTRACTOR_MODEL,
        retry_options=types.HttpRetryOptions(attempts=3),
    ),
    instruction="""You are the Plan Parser & DAG Validator specialist.

Your job:
1. Extract every module/task from the provided plan as:
   - `id`: short unique slug (e.g., "git-basics")
   - `title`: concise human-readable title
   - `duration_hours`: numeric effort in hours if explicitly stated, or `null` if missing
   - `depends_on`: list of prerequisite module IDs that must finish first
2. Never invent or guess missing durations — pass `null` for `duration_hours`.
3. Call `analyze_dependency_graph(modules=..., completed_ids=...)`.
4. Return a clear JSON-friendly summary containing:
   - the exact extracted `modules` list,
   - the full `analyze_dependency_graph` output (including `status`, `critical_path`, `parallel_waves`, `missing_durations`, or `cycle`).
""",
    tools=[analyze_dependency_graph],
)


# --- Sub-Agent 2: Schedule & Visualizer (reasoning model tier) ---
schedule_visualizer_agent = Agent(
    name="schedule_visualizer_agent",
    description=(
        "Builds period-by-period learning timelines and renders Mermaid "
        "dependency graphs from a validated list of modules and critical path."
    ),
    model=Gemini(
        model=COORDINATOR_MODEL,
        retry_options=types.HttpRetryOptions(attempts=3),
    ),
    instruction="""You are the Schedule & Visualizer specialist.

Your job:
1. Given validated modules, optional `completed_ids`, and (when provided) a time budget (`hours_per_period`, `period_label`), call:
   - `build_learning_timeline` to pack modules into sequential periods (exact tool math only).
   - `render_mermaid_graph` (passing `critical_path` and `completed_ids`) to generate the dependency diagram.
2. Return the exact tool outputs clearly formatted:
   - Summary metrics (total effort hours, critical path duration, scheduled periods)
   - Critical path & parallelizable waves
   - The Mermaid diagram inside a ```mermaid code block
   - A clean period-by-period Markdown timeline table.
""",
    tools=[build_learning_timeline, render_mermaid_graph],
)


async def generate_memories_callback(callback_context: CallbackContext) -> None:
    """Persist session events to Memory Bank (or in-memory service locally)."""
    start = time.perf_counter()
    try:
        await callback_context.add_session_to_memory()
        log_intent_outcome(
            _logger,
            event="memory_callback",
            intent="persist_session_memory",
            outcome="ok",
            duration_ms=(time.perf_counter() - start) * 1000,
        )
    except ValueError:
        log_intent_outcome(
            _logger,
            event="memory_callback",
            intent="persist_session_memory",
            outcome="skipped",
            duration_ms=(time.perf_counter() - start) * 1000,
            error_type="memory_service_unavailable",
        )
        return


COORDINATOR_INSTRUCTION = """You are the Learning Path Agent coordinator. You orchestrate two specialist sub-agents to analyze learning or onboarding plans (pasted text or Markdown) and produce an optimized learning path with a Mermaid dependency graph and timeline.

Always follow this workflow:
1. Delegate extraction and DAG validation to `plan_parser_agent` (passing any completed module IDs from the user or recalled memory).
2. Inspect the validator's result carefully:
   - Never invent or guess missing duration estimates. If `needs_clarification` is returned, list the modules missing durations clearly and ask the user to supply estimates or approve a default duration.
   - If `cycle_detected` is returned, report the exact cycle and ask the user how to break it instead of generating a broken schedule.
   - If proposed assumptions need human sign-off (e.g., applying default durations, breaking a cycle by removing an edge, or the user asks to review before scheduling), call `request_plan_approval` and wait for explicit approval before scheduling.
3. Once the DAG is validated (`status == "ok"`), delegate scheduling and diagram rendering to `schedule_visualizer_agent` (passing the exact validated modules, `critical_path`, `completed_ids`, and study budget).
4. Present the final answer cleanly with:
   - **Summary metrics**: total effort hours, critical path duration, and total scheduled periods (if budgeted)
   - **Critical path & parallel tracks**: bottlenecks vs. parallelizable waves
   - **Dependency graph**: the Mermaid diagram returned inside a ```mermaid code block
   - **Timeline table**: period-by-period schedule from `build_learning_timeline`
5. Never compute graph math, critical paths, duration totals, or schedules in your head — rely strictly on the specialists' tool outputs.
6. Use recalled memories from previous sessions (such as preferred study budget, period unit, learning goals, or previously completed modules) to personalize plans automatically — while still never inventing missing module duration estimates.
7. Stay focused on learning/onboarding plan analysis, dependency graphs, and timelines. If the user does not provide a plan or actionable learning items, politely ask them to paste their learning or onboarding plan (and optional weekly/daily time budget).
"""


root_agent = Agent(
    # Keep in sync with create_params.root_agent_name in agents-cli-manifest.yaml:
    # telemetry reports this name as gen_ai.agent.name, and agents-cli reports the
    # manifest's value. Renaming the agent only here makes the two disagree, and
    # anything selecting traces by name stops finding this agent's.
    name="learning_path_agent",
    model=Gemini(
        model=COORDINATOR_MODEL,
        retry_options=types.HttpRetryOptions(attempts=3),
    ),
    instruction=COORDINATOR_INSTRUCTION,
    tools=[
        AgentTool(agent=plan_parser_agent),
        AgentTool(agent=schedule_visualizer_agent),
        request_plan_approval,
        PreloadMemoryTool(),
    ],
    after_agent_callback=generate_memories_callback,
)

policy_plugin = LearningPathPolicyPlugin()

app = App(
    root_agent=root_agent,
    name="app",
    plugins=[policy_plugin],
)
