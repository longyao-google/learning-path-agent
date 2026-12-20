"""Unit tests verifying cross-session memory wiring on learning_path_agent."""

from google.adk.memory.in_memory_memory_service import InMemoryMemoryService
from google.adk.tools.preload_memory_tool import PreloadMemoryTool

from app.agent import generate_memories_callback, root_agent
from app.app_utils import services


def test_agent_has_memory_wired() -> None:
    assert root_agent.after_agent_callback is generate_memories_callback
    assert any(isinstance(t, PreloadMemoryTool) for t in root_agent.tools)


def test_services_returns_in_memory_locally(monkeypatch) -> None:
    monkeypatch.delenv("GOOGLE_CLOUD_AGENT_ENGINE_ID", raising=False)
    services.get_memory_service.cache_clear()
    svc = services.get_memory_service()
    assert isinstance(svc, InMemoryMemoryService)
    services.get_memory_service.cache_clear()
