"""Lightweight FastAPI bridge connecting the React UI to learning-path-agent tools."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from google.adk.runners import InMemoryRunner
from google.genai import types
from pydantic import BaseModel, Field

from app.agent import app as adk_app
from app.tools import (
    analyze_dependency_graph,
    build_learning_timeline,
    render_mermaid_graph,
)

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

api = FastAPI(title="Learning Path Agent UI API", version="0.1.0")
api.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class AnalyzeRequest(BaseModel):
    plan_text: str = Field(..., min_length=1)
    hours_per_period: float = Field(2.0, gt=0)
    period_label: str = Field("day")
    completed_ids: list[str] = Field(default_factory=list)


class ReplanRequest(BaseModel):
    modules: list[dict[str, Any]]
    hours_per_period: float = Field(2.0, gt=0)
    period_label: str = Field("day")
    completed_ids: list[str] = Field(default_factory=list)


def _compute_bundle(
    modules: list[dict[str, Any]],
    hours_per_period: float,
    period_label: str,
    completed_ids: list[str],
) -> dict[str, Any]:
    """Run the deterministic graph, timeline, and Mermaid tools."""
    analysis = analyze_dependency_graph(modules, completed_ids=completed_ids)
    timeline = None
    critical_path = analysis.get("critical_path") if analysis.get("status") == "ok" else None
    if analysis.get("status") == "ok":
        timeline = build_learning_timeline(
            modules,
            hours_per_period=hours_per_period,
            period_label=period_label,
            completed_ids=completed_ids,
        )
    mermaid_res = render_mermaid_graph(
        modules,
        critical_path=critical_path,
        completed_ids=completed_ids,
    )
    return {
        "modules": modules,
        "analysis": analysis,
        "timeline": timeline,
        "mermaid": mermaid_res.get("mermaid") if mermaid_res.get("status") == "ok" else None,
        "mermaid_error": None if mermaid_res.get("status") == "ok" else mermaid_res,
    }


@api.get("/api/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "agent": adk_app.root_agent.name}


@api.post("/api/replan")
def replan(req: ReplanRequest) -> dict[str, Any]:
    return _compute_bundle(
        modules=req.modules,
        hours_per_period=req.hours_per_period,
        period_label=req.period_label,
        completed_ids=req.completed_ids,
    )


@api.post("/api/analyze-plan")
async def analyze_plan(req: AnalyzeRequest) -> dict[str, Any]:
    """Use learning_path_agent to extract structured modules, then return tool outputs."""
    runner = InMemoryRunner(app=adk_app)
    user_id = "ui-user"
    session = await runner.session_service.create_session(
        app_name=adk_app.name,
        user_id=user_id,
    )
    prompt = (
        f"Analyze this learning plan with a budget of {req.hours_per_period} hours per "
        f"{req.period_label}.\n"
        + (f"Already completed module IDs: {req.completed_ids}\n" if req.completed_ids else "")
        + f"\nPlan:\n{req.plan_text}"
    )

    extracted_modules: list[dict[str, Any]] | None = None
    assistant_text = ""

    async for event in runner.run_async(
        user_id=user_id,
        session_id=session.id,
        new_message=types.Content(role="user", parts=[types.Part(text=prompt)]),
    ):
        if not event.content or not event.content.parts:
            continue
        for part in event.content.parts:
            if part.function_call and part.function_call.name in {
                "analyze_dependency_graph",
                "build_learning_timeline",
                "render_mermaid_graph",
            }:
                args = dict(part.function_call.args or {})
                mods = args.get("modules")
                if isinstance(mods, list) and mods:
                    extracted_modules = mods
            if event.is_final_response() and part.text:
                assistant_text += part.text

    if not extracted_modules:
        return {
            "status": "no_modules",
            "assistant_summary": assistant_text.strip(),
            "modules": [],
            "analysis": None,
            "timeline": None,
            "mermaid": None,
        }

    bundle = _compute_bundle(
        modules=extracted_modules,
        hours_per_period=req.hours_per_period,
        period_label=req.period_label,
        completed_ids=req.completed_ids,
    )
    bundle["status"] = "ok"
    bundle["assistant_summary"] = assistant_text.strip()
    bundle["session_id"] = str(session.id or uuid.uuid4())
    return bundle


# Serve built React + Vite frontend when present (e.g., in Cloud Run container)
_DIST_DIR = Path(__file__).resolve().parent / "dist"
if _DIST_DIR.exists():
    _assets_dir = _DIST_DIR / "assets"
    if _assets_dir.exists():
        api.mount("/assets", StaticFiles(directory=_assets_dir), name="assets")

    @api.get("/")
    def serve_index() -> FileResponse:
        return FileResponse(_DIST_DIR / "index.html")

    @api.get("/{full_path:path}")
    def serve_spa(full_path: str) -> FileResponse:
        if full_path.startswith("api/"):
            return FileResponse(_DIST_DIR / "index.html", status_code=404)
        candidate = _DIST_DIR / full_path
        if candidate.is_file():
            return FileResponse(candidate)
        return FileResponse(_DIST_DIR / "index.html")


# Re-export cleanly for JSON consumers if needed
__all__ = ["api", "json"]
