from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class Intent(str, Enum):
    houdini_qa = "houdini_qa"
    node_lookup = "node_lookup"
    vex_help = "vex_help"
    troubleshooting = "troubleshooting"
    general = "general"


class ChatRequest(BaseModel):
    message: str
    tags: list[str] = Field(default_factory=list)


class ChatResponse(BaseModel):
    intent: Intent
    confidence: float
    answer: str
    called_tools: list[str]
    next_actions: list[str]
    knowledge: list[dict[str, Any]] = Field(default_factory=list)


class KnowledgeSearchRequest(BaseModel):
    query: str
    top_k: int = 4
    tags: list[str] = Field(default_factory=list)


class KnowledgeIngestRequest(BaseModel):
    title: str
    text: str
    tags: list[str] = Field(default_factory=list)
