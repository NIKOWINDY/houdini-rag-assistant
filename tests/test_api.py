from fastapi.testclient import TestClient

from app.main import app


def test_system_blueprint_and_health():
    with TestClient(app) as client:
        blueprint = client.get("/api/system/blueprint").json()
        health = client.get("/health").json()
    assert "Houdini" in blueprint["positioning"]
    assert len(blueprint["modules"]) >= 4
    assert health["knowledge_domain"] == "houdini"


def test_chat_and_kb_search():
    with TestClient(app) as client:
        chat = client.post("/api/chat", json={"message": "How do I debug Vellum collisions?"}).json()
        hits = client.post("/api/kb/search", json={"query": "Vellum collision 穿模", "top_k": 3}).json()
    assert chat["intent"] in {"troubleshooting", "houdini_qa", "general"}
    assert "search_houdini_knowledge" in chat["called_tools"]
    assert chat["knowledge"]
    assert hits


def test_upload_text_knowledge():
    with TestClient(app) as client:
        response = client.post(
            "/api/kb/upload",
            data={"tags": "VEX,SOP"},
            files={"file": ("wrangle-notes.md", b"# Wrangle\nUse @Cd to write color attributes.", "text/markdown")},
        ).json()
    assert response["filename"] == "wrangle-notes.md"
    assert response["chunks"] >= 1


def test_frontend_assets_are_served():
    with TestClient(app) as client:
        html = client.get("/").text
        js = client.get("/static/app.js").text
        css = client.get("/static/styles.css").text
    assert "Houdini RAG Assistant" in html
    assert "uploadKb" in js
    assert ".drop-zone" in css
