from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.core.config import get_settings
from app.domain.models import ChatRequest, ChatResponse, KnowledgeIngestRequest, KnowledgeSearchRequest
from app.services.knowledge_base import KnowledgeBaseService
from app.services.orchestrator import HoudiniAssistantOrchestrator


kb = KnowledgeBaseService()
orchestrator = HoudiniAssistantOrchestrator(kb)


@asynccontextmanager
async def lifespan(app: FastAPI):
    kb.ensure_loaded()
    yield


app = FastAPI(title=get_settings().app_name, version="2.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/static", StaticFiles(directory="app/static"), name="static")


@app.get("/")
def index() -> FileResponse:
    return FileResponse("app/static/index.html")


@app.get("/health")
def health() -> dict[str, Any]:
    settings = get_settings()
    return {
        "status": "ok",
        "app": settings.app_name,
        "env": settings.app_env,
        "llm_provider": "deepseek",
        "llm_configured": settings.has_llm_key,
        "llm_model": settings.deepseek_model,
        "embedding_provider": settings.embedding_provider,
        "embedding_model": settings.embedding_model,
        "embedding_configured": settings.embedding_provider == "hash" or settings.has_embedding_key,
        "vector_store": "hash_embedding_int8_quantized",
        "knowledge_domain": "houdini",
        "version": "2.0.0",
    }


@app.get("/api/system/blueprint")
def system_blueprint() -> dict[str, Any]:
    return orchestrator.system_blueprint()


@app.post("/api/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    return orchestrator.handle_chat(request)


@app.post("/api/kb/search")
def knowledge_search(request: KnowledgeSearchRequest) -> list[dict[str, Any]]:
    return kb.search(request.query, request.top_k, request.tags)


@app.get("/api/kb/stats")
def knowledge_stats() -> dict[str, Any]:
    return kb.stats()


@app.post("/api/kb/ingest")
def knowledge_ingest(request: KnowledgeIngestRequest) -> dict[str, Any]:
    return kb.ingest_text(request.title, request.text, request.tags)


@app.post("/api/kb/upload")
async def knowledge_upload(file: UploadFile = File(...), tags: str = Form("")) -> dict[str, Any]:
    filename = file.filename or "houdini-notes.txt"
    suffix = filename.lower().rsplit(".", 1)[-1] if "." in filename else ""
    if suffix not in {"md", "txt"}:
        raise HTTPException(status_code=400, detail="当前仅支持上传 .md 或 .txt 文件")
    raw = await file.read()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = raw.decode("gb18030", errors="ignore")
    parsed_tags = [tag.strip() for tag in tags.split(",") if tag.strip()]
    return kb.ingest_file(filename, text, parsed_tags or ["upload"])
