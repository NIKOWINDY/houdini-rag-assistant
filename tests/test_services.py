from pathlib import Path

from app.domain.models import ChatRequest
from app.services.knowledge_base import KnowledgeBaseService, QuantizedHashVectorIndex
from app.services.orchestrator import HoudiniAssistantOrchestrator


def build_stack(tmp_path: Path):
    kb = KnowledgeBaseService(QuantizedHashVectorIndex(tmp_path / "vector.json"))
    kb.bootstrap()
    orchestrator = HoudiniAssistantOrchestrator(kb=kb)
    return kb, orchestrator


def test_houdini_kb_bootstrap_and_tags(tmp_path: Path):
    kb, _ = build_stack(tmp_path)
    hits = kb.search("Solver SOP 生长", top_k=3)
    vex_hits = kb.search("Attribute Wrangle point prim detail", top_k=3, tags=["VEX"])
    assert hits
    assert hits[0]["metadata"]["title"]
    assert vex_hits
    assert "VEX" in vex_hits[0]["metadata"]["tags"]


def test_ingest_text_chunks(tmp_path: Path):
    kb, _ = build_stack(tmp_path)
    text = "VEX note. " * 400
    result = kb.ingest_text("Long VEX Note", text, ["VEX"])
    assert result["chunks"] > 1
    assert kb.search("Long VEX Note", tags=["VEX"])


def test_orchestrator_chat(tmp_path: Path):
    _, orchestrator = build_stack(tmp_path)
    response = orchestrator.handle_chat(ChatRequest(message="Vellum collision 穿模怎么排查？"))
    assert response.intent.value == "troubleshooting"
    assert "search_houdini_knowledge" in response.called_tools
    assert response.knowledge
    assert response.next_actions
