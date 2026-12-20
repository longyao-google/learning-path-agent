"""Unit tests for deterministic learning-path-agent tools."""

from app.tools import (
    analyze_dependency_graph,
    build_learning_timeline,
    render_mermaid_graph,
)


SAMPLE_MODULES = [
    {"id": "setup", "title": "Dev Environment (Local)", "duration_hours": 2, "depends_on": []},
    {"id": "git", "title": "Git & Code Review", "duration_hours": 2, "depends_on": ["setup"]},
    {"id": "backend", "title": "Backend Architecture", "duration_hours": 6, "depends_on": ["setup"]},
    {"id": "testing", "title": "Integration Testing", "duration_hours": 3, "depends_on": ["git", "backend"]},
    {"id": "deploy", "title": "Prod Deployment", "duration_hours": 2, "depends_on": ["testing"]},
]


def test_analyze_dependency_graph_critical_path_and_waves() -> None:
    result = analyze_dependency_graph(SAMPLE_MODULES)
    assert result["status"] == "ok"
    assert result["total_effort_hours"] == 15.0
    assert result["critical_path"] == ["setup", "backend", "testing", "deploy"]
    assert result["critical_path_hours"] == 13.0
    assert result["parallel_waves"] == [["setup"], ["backend", "git"], ["testing"], ["deploy"]]

    schedule = {n["id"]: n for n in result["node_schedule"]}
    assert schedule["git"]["slack_hours"] == 4.0
    assert schedule["backend"]["slack_hours"] == 0.0
    assert schedule["backend"]["on_critical_path"] is True
    assert schedule["git"]["on_critical_path"] is False


def test_analyze_dependency_graph_completed_modules() -> None:
    result = analyze_dependency_graph(SAMPLE_MODULES, completed_ids=["setup", "backend", "unknown"])
    assert result["status"] == "ok"
    assert result["total_effort_hours"] == 7.0
    assert result["critical_path"] == ["git", "testing", "deploy"]
    assert result["critical_path_hours"] == 7.0
    assert result["completed_ids"] == ["backend", "setup"]
    assert any("unknown" in w for w in result["warnings"])


def test_analyze_dependency_graph_cycle_detected() -> None:
    cyclic = [
        {"id": "a", "title": "A", "duration_hours": 1, "depends_on": ["c"]},
        {"id": "b", "title": "B", "duration_hours": 1, "depends_on": ["a"]},
        {"id": "c", "title": "C", "duration_hours": 1, "depends_on": ["b"]},
    ]
    result = analyze_dependency_graph(cyclic)
    assert result["status"] == "error"
    assert result["error_type"] == "cycle_detected"
    assert result["cycle"][0] == result["cycle"][-1]
    assert set(result["cycle"]) == {"a", "b", "c"}


def test_analyze_dependency_graph_missing_dependency() -> None:
    mods = [
        {"id": "a", "title": "A", "duration_hours": 1, "depends_on": ["nonexistent"]},
    ]
    result = analyze_dependency_graph(mods)
    assert result["status"] == "error"
    assert result["error_type"] == "missing_dependency"
    assert result["missing"] == [{"module_id": "a", "missing_dependency": "nonexistent"}]


def test_analyze_dependency_graph_missing_durations_flags_clarification() -> None:
    mods = [
        {"id": "a", "title": "Intro", "duration_hours": 2, "depends_on": []},
        {"id": "b", "title": "Deep Dive", "duration_hours": None, "depends_on": ["a"]},
    ]
    result = analyze_dependency_graph(mods)
    assert result["status"] == "needs_clarification"
    assert result["missing_durations"] == [{"id": "b", "title": "Deep Dive"}]


def test_analyze_dependency_graph_invalid_input() -> None:
    assert analyze_dependency_graph([])["error_type"] == "invalid_input"
    bad = [{"id": "a", "title": "A", "duration_hours": -2, "depends_on": []}]
    assert analyze_dependency_graph(bad)["error_type"] == "invalid_input"


def test_build_learning_timeline_packs_periods() -> None:
    result = build_learning_timeline(SAMPLE_MODULES, hours_per_period=5.0, period_label="day")
    assert result["status"] == "ok"
    assert result["total_effort_hours"] == 15.0
    assert result["total_periods"] == 3
    scheduled_total = sum(p["hours_scheduled"] for p in result["periods"])
    assert scheduled_total == 15.0
    assert result["periods"][0]["label"] == "Day 1"


def test_build_learning_timeline_invalid_budget() -> None:
    result = build_learning_timeline(SAMPLE_MODULES, hours_per_period=0)
    assert result["status"] == "error"
    assert result["error_type"] == "invalid_budget"


def test_build_learning_timeline_propagates_cycle_error() -> None:
    cyclic = [
        {"id": "x", "title": "X", "duration_hours": 1, "depends_on": ["y"]},
        {"id": "y", "title": "Y", "duration_hours": 1, "depends_on": ["x"]},
    ]
    result = build_learning_timeline(cyclic, hours_per_period=2.0)
    assert result["status"] == "error"
    assert result["error_type"] == "cycle_detected"


def test_render_mermaid_graph_valid_and_escaped() -> None:
    mods = [
        {"id": "1-setup", "title": 'Setup "Dev" (Local)', "duration_hours": 2, "depends_on": []},
        {"id": "2-run", "title": "Run <Tests>", "duration_hours": 3, "depends_on": ["1-setup"]},
    ]
    result = render_mermaid_graph(mods, critical_path=["1-setup", "2-run"], completed_ids=["1-setup"])
    assert result["status"] == "ok"
    diagram = result["mermaid"]
    assert diagram.startswith("flowchart LR")
    assert "n_1_setup[" in diagram
    assert "n_1_setup --> n_2_run" in diagram
    assert "classDef done" in diagram
    assert "classDef critical" in diagram
    assert "&lt;Tests&gt;" in diagram


def test_render_mermaid_graph_errors() -> None:
    assert render_mermaid_graph([])["error_type"] == "invalid_input"
    missing = [{"id": "a", "title": "A", "duration_hours": 1, "depends_on": ["ghost"]}]
    assert render_mermaid_graph(missing)["error_type"] == "missing_dependency"
