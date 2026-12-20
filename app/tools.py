"""Deterministic dependency graph, critical-path, timeline, and Mermaid tools."""

from __future__ import annotations

import math
import re
import time
from collections import defaultdict, deque
from typing import Any

from google.adk.tools import ToolContext

from app.observability import get_structured_logger, log_intent_outcome

_logger = get_structured_logger("learning_path_agent.tools")


def _validate_and_normalize(
    modules: list[dict[str, Any]],
    completed_ids: list[str] | None = None,
) -> tuple[dict[str, dict[str, Any]], set[str], list[str], dict[str, Any] | None]:
    """Validate module dicts and return (by_id, completed_set, warnings, error)."""
    if not isinstance(modules, list) or not modules:
        return (
            {},
            set(),
            [],
            {
                "status": "error",
                "error_type": "invalid_input",
                "details": ["modules must be a non-empty list of module objects."],
            },
        )

    errors: list[str] = []
    missing_durations: list[dict[str, Any]] = []
    by_id: dict[str, dict[str, Any]] = {}

    for idx, raw in enumerate(modules):
        if not isinstance(raw, dict):
            errors.append(f"Module at index {idx} must be an object/dict.")
            continue

        mod_id = raw.get("id")
        title = raw.get("title")
        if not isinstance(mod_id, str) or not mod_id.strip():
            errors.append(f"Module at index {idx} is missing a non-empty string 'id'.")
            continue
        mod_id = mod_id.strip()

        if mod_id in by_id:
            errors.append(f"Duplicate module id: '{mod_id}'.")
            continue

        if not isinstance(title, str) or not title.strip():
            errors.append(f"Module '{mod_id}' is missing a non-empty string 'title'.")
            continue
        title = title.strip()

        raw_duration = raw.get("duration_hours")
        duration: float | None
        if raw_duration is None:
            duration = None
        elif isinstance(raw_duration, bool) or not isinstance(raw_duration, (int, float)):
            errors.append(
                f"Module '{mod_id}' has invalid duration_hours: {raw_duration!r}."
            )
            continue
        elif math.isnan(raw_duration) or math.isinf(raw_duration) or raw_duration < 0:
            errors.append(
                f"Module '{mod_id}' duration_hours must be a finite number >= 0."
            )
            continue
        else:
            duration = float(raw_duration)

        raw_deps = raw.get("depends_on") or []
        if not isinstance(raw_deps, list) or not all(
            isinstance(d, str) and d.strip() for d in raw_deps
        ):
            errors.append(
                f"Module '{mod_id}' depends_on must be a list of non-empty string IDs."
            )
            continue
        depends_on = list(dict.fromkeys(d.strip() for d in raw_deps))

        if duration is None:
            missing_durations.append({"id": mod_id, "title": title})

        by_id[mod_id] = {
            "id": mod_id,
            "title": title,
            "duration_hours": duration,
            "depends_on": depends_on,
        }

    if errors:
        return (
            {},
            set(),
            [],
            {"status": "error", "error_type": "invalid_input", "details": errors},
        )

    missing_deps: list[dict[str, str]] = []
    for mod_id, mod in by_id.items():
        for dep in mod["depends_on"]:
            if dep not in by_id:
                missing_deps.append({"module_id": mod_id, "missing_dependency": dep})

    if missing_deps:
        return (
            {},
            set(),
            [],
            {
                "status": "error",
                "error_type": "missing_dependency",
                "missing": missing_deps,
            },
        )

    warnings: list[str] = []
    completed_set: set[str] = set()
    for cid in completed_ids or []:
        if not isinstance(cid, str) or not cid.strip():
            continue
        cid_clean = cid.strip()
        if cid_clean not in by_id:
            warnings.append(f"Completed module id '{cid_clean}' was not found in modules.")
        else:
            completed_set.add(cid_clean)

    # Check cycles even before missing durations so contradictions are caught early.
    cycle = _find_cycle(by_id)
    if cycle is not None:
        return (
            {},
            set(),
            warnings,
            {
                "status": "error",
                "error_type": "cycle_detected",
                "cycle": cycle,
                "message": "Circular dependency detected: " + " -> ".join(cycle),
            },
        )

    # Flag missing durations for remaining (non-completed) modules.
    uncompleted_missing = [m for m in missing_durations if m["id"] not in completed_set]
    if uncompleted_missing:
        return (
            {},
            set(),
            warnings,
            {
                "status": "needs_clarification",
                "missing_durations": uncompleted_missing,
                "message": (
                    "Some modules are missing duration_hours. Ask the user to provide "
                    "estimates or approve a default duration before finalizing totals."
                ),
            },
        )

    return by_id, completed_set, warnings, None


def _find_cycle(by_id: dict[str, dict[str, Any]]) -> list[str] | None:
    """Return a cycle path like ['a', 'b', 'c', 'a'] if one exists, else None."""
    state: dict[str, int] = {}  # 0=unvisited, 1=visiting, 2=done
    stack: list[str] = []
    stack_pos: dict[str, int] = {}

    def dfs(node: str) -> list[str] | None:
        state[node] = 1
        stack_pos[node] = len(stack)
        stack.append(node)
        for dep in by_id[node]["depends_on"]:
            dep_state = state.get(dep, 0)
            if dep_state == 1:
                cycle_slice = stack[stack_pos[dep] :]
                # Reverse so arrow reads prerequisite -> dependent -> prerequisite
                return [dep, *reversed(cycle_slice)]
            if dep_state == 0:
                found = dfs(dep)
                if found is not None:
                    return found
        stack.pop()
        stack_pos.pop(node, None)
        state[node] = 2
        return None

    for node in by_id:
        if state.get(node, 0) == 0:
            found = dfs(node)
            if found is not None:
                return found
    return None


def analyze_dependency_graph(
    modules: list[dict[str, Any]],
    completed_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Validate a learning module DAG and compute topological order, waves, and critical path.

    Args:
        modules: List of module dicts, each with:
            - id (str): Unique short identifier (e.g., "git-basics").
            - title (str): Human-readable module title.
            - duration_hours (float | None): Estimated effort in hours. Pass None if
              the source plan does not specify a duration.
            - depends_on (list[str]): Prerequisite module IDs that must finish first.
        completed_ids: Optional list of module IDs the learner has already completed.

    Returns:
        Dict with status "ok" and graph analysis (topological_order, parallel_waves,
        total_effort_hours, critical_path, critical_path_hours, node_schedule,
        completed_ids, warnings), or a structured error / needs_clarification dict.
    """
    start = time.perf_counter()
    by_id, completed_set, warnings, error = _validate_and_normalize(modules, completed_ids)
    if error is not None:
        log_intent_outcome(
            _logger,
            event="tool_execution",
            intent="analyze_dependency_graph",
            outcome=str(error.get("status", "error")),
            duration_ms=(time.perf_counter() - start) * 1000,
            error_type=error.get("error_type"),
            details={"module_count": len(modules) if isinstance(modules, list) else 0},
        )
        return error

    active_ids = [mid for mid in by_id if mid not in completed_set]
    if not active_ids:
        return {
            "status": "ok",
            "topological_order": [],
            "parallel_waves": [],
            "total_effort_hours": 0.0,
            "critical_path": [],
            "critical_path_hours": 0.0,
            "node_schedule": [],
            "completed_ids": sorted(completed_set),
            "warnings": warnings,
        }

    # Build active subgraph (prerequisites in completed_set are already unlocked).
    active_set = set(active_ids)
    deps: dict[str, list[str]] = {
        mid: [d for d in by_id[mid]["depends_on"] if d in active_set]
        for mid in active_ids
    }
    dependents: dict[str, list[str]] = defaultdict(list)
    in_degree: dict[str, int] = {}
    for mid in active_ids:
        in_degree[mid] = len(deps[mid])
        for d in deps[mid]:
            dependents[d].append(mid)

    # Kahn's topological sort + parallel waves (layers).
    topo_order: list[str] = []
    parallel_waves: list[list[str]] = []
    frontier = deque(sorted(mid for mid in active_ids if in_degree[mid] == 0))
    while frontier:
        wave = list(frontier)
        parallel_waves.append(wave)
        next_frontier: list[str] = []
        for mid in wave:
            topo_order.append(mid)
            for child in dependents[mid]:
                in_degree[child] -= 1
                if in_degree[child] == 0:
                    next_frontier.append(child)
        frontier = deque(sorted(next_frontier))

    # Forward pass: ES / EF
    es: dict[str, float] = {}
    ef: dict[str, float] = {}
    for mid in topo_order:
        dur = float(by_id[mid]["duration_hours"])
        es[mid] = max((ef[d] for d in deps[mid]), default=0.0)
        ef[mid] = round(es[mid] + dur, 4)

    critical_duration = max(ef.values(), default=0.0)

    # Backward pass: LS / LF
    ls: dict[str, float] = {}
    lf: dict[str, float] = {}
    for mid in reversed(topo_order):
        dur = float(by_id[mid]["duration_hours"])
        lf[mid] = min((ls[c] for c in dependents[mid]), default=critical_duration)
        ls[mid] = round(lf[mid] - dur, 4)

    # Extract one deterministic critical path from a zero-slack start to a zero-slack sink.
    critical_path: list[str] = []
    tol = 1e-6
    starts = sorted(mid for mid in active_ids if not deps[mid] and abs(ls[mid] - es[mid]) <= tol)
    if starts:
        # Pick start on the longest chain ending at critical_duration
        def _best_critical_from(node: str) -> list[str]:
            next_nodes = sorted(
                c
                for c in dependents[node]
                if abs(ls[c] - es[c]) <= tol and abs(es[c] - ef[node]) <= tol
            )
            if not next_nodes:
                return [node]
            best_tail = max(
                (_best_critical_from(c) for c in next_nodes),
                key=lambda path: sum(float(by_id[n]["duration_hours"]) for n in path),
            )
            return [node, *best_tail]

        critical_path = max(
            (_best_critical_from(s) for s in starts),
            key=lambda path: sum(float(by_id[n]["duration_hours"]) for n in path),
        )

    critical_set = set(critical_path)
    total_effort = round(sum(float(by_id[mid]["duration_hours"]) for mid in active_ids), 4)

    node_schedule = [
        {
            "id": mid,
            "title": by_id[mid]["title"],
            "duration_hours": float(by_id[mid]["duration_hours"]),
            "depends_on": deps[mid],
            "earliest_start": round(es[mid], 4),
            "earliest_finish": round(ef[mid], 4),
            "latest_start": round(ls[mid], 4),
            "latest_finish": round(lf[mid], 4),
            "slack_hours": round(max(0.0, ls[mid] - es[mid]), 4),
            "on_critical_path": mid in critical_set,
        }
        for mid in topo_order
    ]

    result = {
        "status": "ok",
        "topological_order": topo_order,
        "parallel_waves": parallel_waves,
        "total_effort_hours": total_effort,
        "critical_path": critical_path,
        "critical_path_hours": round(critical_duration, 4),
        "node_schedule": node_schedule,
        "completed_ids": sorted(completed_set),
        "warnings": warnings,
    }
    log_intent_outcome(
        _logger,
        event="tool_execution",
        intent="analyze_dependency_graph",
        outcome="ok",
        duration_ms=(time.perf_counter() - start) * 1000,
        details={
            "module_count": len(modules),
            "completed_count": len(completed_set),
            "total_effort_hours": total_effort,
            "critical_path_hours": round(critical_duration, 4),
            "wave_count": len(parallel_waves),
        },
    )
    return result


def build_learning_timeline(
    modules: list[dict[str, Any]],
    hours_per_period: float,
    period_label: str = "day",
    completed_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Pack modules into sequential study periods honoring dependencies and critical path.

    Args:
        modules: List of module dicts (id, title, duration_hours, depends_on).
        hours_per_period: Available study hours per period (must be > 0).
        period_label: Unit name for each period (e.g., "day", "week").
        completed_ids: Optional list of module IDs already completed.

    Returns:
        Dict with status "ok", period-by-period schedule, total_periods,
        total_effort_hours, critical_path, critical_path_hours, warnings —
        or a structured error / needs_clarification dict.
    """
    start = time.perf_counter()
    if (
        isinstance(hours_per_period, bool)
        or not isinstance(hours_per_period, (int, float))
        or math.isnan(hours_per_period)
        or math.isinf(hours_per_period)
        or hours_per_period <= 0
    ):
        err = {
            "status": "error",
            "error_type": "invalid_budget",
            "message": "hours_per_period must be a finite positive number.",
        }
        log_intent_outcome(
            _logger,
            event="tool_execution",
            intent="build_learning_timeline",
            outcome="error",
            duration_ms=(time.perf_counter() - start) * 1000,
            error_type="invalid_budget",
            details={"hours_per_period": hours_per_period, "period_label": period_label},
        )
        return err

    analysis = analyze_dependency_graph(modules, completed_ids=completed_ids)
    if analysis["status"] != "ok":
        log_intent_outcome(
            _logger,
            event="tool_execution",
            intent="build_learning_timeline",
            outcome=str(analysis.get("status", "error")),
            duration_ms=(time.perf_counter() - start) * 1000,
            error_type=analysis.get("error_type"),
        )
        return analysis

    label = (period_label or "day").strip().lower()
    if not label:
        label = "day"

    budget = float(hours_per_period)
    node_map = {n["id"]: n for n in analysis["node_schedule"]}
    remaining: dict[str, float] = {
        nid: float(info["duration_hours"]) for nid, info in node_map.items()
    }
    in_progress_or_pending = set(remaining.keys())
    finished: set[str] = set()

    # Handle zero-hour modules immediately as completed milestones.
    zero_hour_notes: list[str] = []
    periods: list[dict[str, Any]] = []
    period_num = 1
    tol = 1e-6

    while in_progress_or_pending:
        # Unlock any zero-hour modules whose prerequisites are finished.
        unlocked_zero = True
        while unlocked_zero:
            unlocked_zero = False
            for nid in sorted(in_progress_or_pending):
                if remaining[nid] <= tol and all(d in finished for d in node_map[nid]["depends_on"]):
                    finished.add(nid)
                    in_progress_or_pending.remove(nid)
                    zero_hour_notes.append(f"'{nid}' (0h) unlocked at {label} {period_num}.")
                    unlocked_zero = True

        if not in_progress_or_pending:
            break

        capacity = budget
        items: list[dict[str, Any]] = []

        # Greedily schedule ready modules, prioritizing critical path & least slack.
        while capacity > tol:
            ready = [
                nid
                for nid in in_progress_or_pending
                if all(d in finished for d in node_map[nid]["depends_on"])
            ]
            if not ready:
                break
            ready.sort(
                key=lambda nid: (
                    0 if node_map[nid]["on_critical_path"] else 1,
                    node_map[nid]["slack_hours"],
                    node_map[nid]["earliest_start"],
                    nid,
                )
            )
            chosen = ready[0]
            alloc = min(capacity, remaining[chosen])
            alloc = round(alloc, 4)
            remaining[chosen] = round(remaining[chosen] - alloc, 4)
            capacity = round(capacity - alloc, 4)
            completed_now = remaining[chosen] <= tol
            items.append(
                {
                    "id": chosen,
                    "title": node_map[chosen]["title"],
                    "hours": alloc,
                    "completed": completed_now,
                    "on_critical_path": node_map[chosen]["on_critical_path"],
                }
            )
            if completed_now:
                finished.add(chosen)
                in_progress_or_pending.remove(chosen)
            # Only start next dependent in a later loop iteration if it unlocks now.

        periods.append(
            {
                "period": period_num,
                "label": f"{label.capitalize()} {period_num}",
                "hours_scheduled": round(budget - capacity, 4),
                "items": items,
            }
        )
        period_num += 1

    warnings = list(analysis["warnings"]) + zero_hour_notes

    result = {
        "status": "ok",
        "period_label": label,
        "hours_per_period": budget,
        "total_periods": len(periods),
        "total_effort_hours": analysis["total_effort_hours"],
        "critical_path": analysis["critical_path"],
        "critical_path_hours": analysis["critical_path_hours"],
        "periods": periods,
        "completed_ids": analysis["completed_ids"],
        "warnings": warnings,
    }
    log_intent_outcome(
        _logger,
        event="tool_execution",
        intent="build_learning_timeline",
        outcome="ok",
        duration_ms=(time.perf_counter() - start) * 1000,
        details={
            "period_label": label,
            "hours_per_period": budget,
            "total_periods": len(periods),
            "total_effort_hours": analysis["total_effort_hours"],
        },
    )
    return result


def _safe_mermaid_id(raw_id: str) -> str:
    """Convert an arbitrary module ID into a safe Mermaid node identifier."""
    cleaned = re.sub(r"[^A-Za-z0-9_]", "_", raw_id.strip())
    if not cleaned:
        cleaned = "node"
    if cleaned[0].isdigit():
        cleaned = f"n_{cleaned}"
    return cleaned


def _escape_mermaid_label(text: str) -> str:
    """Escape characters that can break quoted Mermaid labels."""
    return (
        text.replace('"', "'")
        .replace("\r", " ")
        .replace("\n", " ")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def render_mermaid_graph(
    modules: list[dict[str, Any]],
    critical_path: list[str] | None = None,
    completed_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Render a valid Mermaid flowchart LR dependency graph.

    Args:
        modules: List of module dicts (id, title, duration_hours, depends_on).
        critical_path: Optional list of module IDs on the critical path to highlight.
        completed_ids: Optional list of completed module IDs to style as done.

    Returns:
        Dict with status "ok" and "mermaid" string (including fenced diagram body),
        or a structured error dict.
    """
    start = time.perf_counter()
    if not isinstance(modules, list) or not modules:
        log_intent_outcome(
            _logger,
            event="tool_execution",
            intent="render_mermaid_graph",
            outcome="error",
            duration_ms=(time.perf_counter() - start) * 1000,
            error_type="invalid_input",
        )
        return {
            "status": "error",
            "error_type": "invalid_input",
            "message": "modules must be a non-empty list of module objects.",
        }

    known_ids: dict[str, dict[str, Any]] = {}
    for idx, raw in enumerate(modules):
        if not isinstance(raw, dict):
            return {
                "status": "error",
                "error_type": "invalid_input",
                "message": f"Module at index {idx} must be an object/dict.",
            }
        mod_id = raw.get("id")
        title = raw.get("title")
        if not isinstance(mod_id, str) or not mod_id.strip():
            return {
                "status": "error",
                "error_type": "invalid_input",
                "message": f"Module at index {idx} is missing a non-empty string 'id'.",
            }
        if not isinstance(title, str) or not title.strip():
            return {
                "status": "error",
                "error_type": "invalid_input",
                "message": f"Module '{mod_id}' is missing a non-empty string 'title'.",
            }
        known_ids[mod_id.strip()] = {
            "id": mod_id.strip(),
            "title": title.strip(),
            "duration_hours": raw.get("duration_hours"),
            "depends_on": [
                d.strip()
                for d in (raw.get("depends_on") or [])
                if isinstance(d, str) and d.strip()
            ],
        }

    missing_deps: list[dict[str, str]] = []
    for mod_id, mod in known_ids.items():
        for dep in mod["depends_on"]:
            if dep not in known_ids:
                missing_deps.append({"module_id": mod_id, "missing_dependency": dep})
    if missing_deps:
        return {
            "status": "error",
            "error_type": "missing_dependency",
            "missing": missing_deps,
        }

    # Ensure unique sanitized node IDs even if two raw IDs sanitize identically.
    id_map: dict[str, str] = {}
    used_safe_ids: set[str] = set()
    for mod_id in known_ids:
        base = _safe_mermaid_id(mod_id)
        candidate = base
        suffix = 2
        while candidate in used_safe_ids:
            candidate = f"{base}_{suffix}"
            suffix += 1
        id_map[mod_id] = candidate
        used_safe_ids.add(candidate)

    crit_set = {c.strip() for c in (critical_path or []) if isinstance(c, str)}
    done_set = {c.strip() for c in (completed_ids or []) if isinstance(c, str)}

    lines: list[str] = ["flowchart LR"]
    for mod_id, mod in known_ids.items():
        safe_id = id_map[mod_id]
        dur = mod["duration_hours"]
        dur_text = f"{dur:g}h" if isinstance(dur, (int, float)) and not isinstance(dur, bool) else "?h"
        label = _escape_mermaid_label(f"{mod['title']} ({dur_text})")
        lines.append(f'    {safe_id}["{label}"]')

    for mod_id, mod in known_ids.items():
        target = id_map[mod_id]
        for dep in mod["depends_on"]:
            source = id_map[dep]
            lines.append(f"    {source} --> {target}")

    styled_crit = [id_map[m] for m in known_ids if m in crit_set and m not in done_set]
    styled_done = [id_map[m] for m in known_ids if m in done_set]
    if styled_crit:
        lines.append("    classDef critical stroke:#d93025,stroke-width:2px,fill:#fce8e6;")
        lines.append(f"    class {','.join(styled_crit)} critical;")
    if styled_done:
        lines.append("    classDef done stroke:#188038,stroke-width:2px,fill:#e6f4ea;")
        lines.append(f"    class {','.join(styled_done)} done;")

    mermaid_text = "\n".join(lines)
    log_intent_outcome(
        _logger,
        event="tool_execution",
        intent="render_mermaid_graph",
        outcome="ok",
        duration_ms=(time.perf_counter() - start) * 1000,
        details={
            "node_count": len(known_ids),
            "critical_count": len(styled_crit),
            "completed_count": len(styled_done),
        },
    )
    return {
        "status": "ok",
        "mermaid": mermaid_text,
    }


def request_plan_approval(
    summary: str,
    proposed_assumptions: list[str],
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Pause orchestration for explicit human approval of proposed plan assumptions.

    Uses ADK's native ``ToolContext.request_confirmation`` when available and
    always returns a structured status dict for A2A/UI clients.

    Args:
        summary: Short description of the plan or change awaiting sign-off.
        proposed_assumptions: Concrete assumptions or edits to confirm (e.g.,
            default duration estimates or which dependency edge to remove to
            break a cycle).
        tool_context: ADK ToolContext injected automatically at runtime.

    Returns:
        Dict with status "pending_approval", "approved", "rejected", or "error".
    """
    start = time.perf_counter()
    if not isinstance(summary, str) or not summary.strip():
        log_intent_outcome(
            _logger,
            event="hitl_gate",
            intent="request_plan_approval",
            outcome="error",
            duration_ms=(time.perf_counter() - start) * 1000,
            error_type="invalid_input",
        )
        return {
            "status": "error",
            "error_type": "invalid_input",
            "message": "summary must be a non-empty string.",
        }

    clean_summary = summary.strip()
    clean_assumptions = [
        a.strip() for a in (proposed_assumptions or []) if isinstance(a, str) and a.strip()
    ]

    confirmation = getattr(tool_context, "tool_confirmation", None) if tool_context else None
    if confirmation is not None:
        if confirmation.confirmed:
            log_intent_outcome(
                _logger,
                event="hitl_gate",
                intent="request_plan_approval",
                outcome="approved",
                duration_ms=(time.perf_counter() - start) * 1000,
                details={"assumption_count": len(clean_assumptions)},
            )
            return {
                "status": "approved",
                "summary": clean_summary,
                "proposed_assumptions": clean_assumptions,
                "payload": confirmation.payload,
            }

        log_intent_outcome(
            _logger,
            event="hitl_gate",
            intent="request_plan_approval",
            outcome="rejected",
            duration_ms=(time.perf_counter() - start) * 1000,
            details={"assumption_count": len(clean_assumptions)},
        )
        return {
            "status": "rejected",
            "summary": clean_summary,
            "proposed_assumptions": clean_assumptions,
            "payload": confirmation.payload,
            "message": (
                "Human reviewer rejected or requested changes. Ask what to revise "
                "before finalizing the learning timeline."
            ),
        }

    payload = {
        "summary": clean_summary,
        "proposed_assumptions": clean_assumptions,
    }
    if tool_context is not None and hasattr(tool_context, "request_confirmation"):
        tool_context.request_confirmation(
            hint=f"Please review and approve: {clean_summary}",
            payload=payload,
        )

    log_intent_outcome(
        _logger,
        event="hitl_gate",
        intent="request_plan_approval",
        outcome="pending_approval",
        duration_ms=(time.perf_counter() - start) * 1000,
        details={"assumption_count": len(clean_assumptions)},
    )
    return {
        "status": "pending_approval",
        "summary": clean_summary,
        "proposed_assumptions": clean_assumptions,
        "message": (
            "Paused for human approval. Present the proposed assumptions clearly "
            "and ask the user to approve or specify edits before finalizing the timeline."
        ),
    }
