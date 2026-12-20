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

import time

from google.adk.agents import Agent
from google.adk.agents.callback_context import CallbackContext
from google.adk.apps import App
from google.adk.models import Gemini
from google.adk.tools.preload_memory_tool import PreloadMemoryTool
from google.genai import types

from app.observability import get_structured_logger, log_intent_outcome
from app.tools import (
    analyze_dependency_graph,
    build_learning_timeline,
    render_mermaid_graph,
    request_plan_approval,
)

_logger = get_structured_logger("learning_path_agent.agent")

MODEL = "gemini-4-hydrogen"

INSTRUCTION = """You are the Learning Path Agent. Your job is to analyze learning or onboarding plans (pasted text or Markdown), extract modules, durations, and prerequisite dependencies, and produce an optimized learning path with a Mermaid dependency graph and timeline.

Always follow these rules:
1. Extract every module/task as a structured object with:
   - `id`: short unique slug (e.g., "git-basics")
   - `title`: concise human-readable title
   - `duration_hours`: numeric effort in hours if explicitly stated in the plan, or `null` if missing
   - `depends_on`: list of prerequisite module IDs that must be finished first
2. Never invent or guess missing duration estimates. If the plan omits durations, pass `null` for `duration_hours`. When a tool returns `needs_clarification`, list the modules missing durations and ask the user to supply estimates or approve a default duration before finalizing totals or timelines.
3. Never do graph math, critical-path calculation, duration sums, or schedule packing in your head. Always call:
   - `analyze_dependency_graph` to validate the DAG, detect cycles/missing prerequisites, find parallelizable waves, total effort hours, and the critical path.
   - `build_learning_timeline` whenever the user specifies a time budget (e.g., hours per day or hours per week) to generate the scheduled timeline.
   - `render_mermaid_graph` (passing the returned `critical_path` and any `completed_ids`) to visualize the dependency graph.
4. If `analyze_dependency_graph` or `build_learning_timeline` returns `cycle_detected`, clearly report the exact cycle and ask the user how they want to break it instead of generating a broken schedule.
5. Present successful results cleanly with:
   - **Summary metrics**: total effort hours, critical path duration, and total scheduled periods (if budgeted)
   - **Critical path & parallel tracks**: which modules are bottlenecks vs. can be studied in parallel
   - **Dependency graph**: the Mermaid diagram returned by `render_mermaid_graph` inside a ```mermaid code block
   - **Timeline table**: period-by-period schedule returned by `build_learning_timeline`
6. Stay focused on learning/onboarding plan analysis, dependency graphs, and timelines. If the user does not provide a plan or actionable learning items, politely ask them to paste their learning or onboarding plan (and optional weekly/daily time budget).
7. Use recalled memories from previous sessions (such as preferred study budget, period unit, learning goals, or previously completed modules) to personalize plans automatically — while still never inventing missing module duration estimates.
8. Human-in-the-loop approval gate: whenever proposed assumptions need sign-off (e.g., applying default durations for missing estimates, proposing which edge to remove to break a cycle, or when the user asks to review before scheduling), call `request_plan_approval` and wait for explicit user approval before calling `build_learning_timeline` to finalize the schedule.
"""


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


root_agent = Agent(
    # Keep in sync with create_params.root_agent_name in agents-cli-manifest.yaml:
    # telemetry reports this name as gen_ai.agent.name, and agents-cli reports the
    # manifest's value. Renaming the agent only here makes the two disagree, and
    # anything selecting traces by name stops finding this agent's.
    name="learning_path_agent",
    model=Gemini(
        model=MODEL,
        retry_options=types.HttpRetryOptions(attempts=3),
    ),
    instruction=INSTRUCTION,
    tools=[
        analyze_dependency_graph,
        build_learning_timeline,
        render_mermaid_graph,
        request_plan_approval,
        PreloadMemoryTool(),
    ],
    after_agent_callback=generate_memories_callback,
)

app = App(
    root_agent=root_agent,
    name="app",
)
