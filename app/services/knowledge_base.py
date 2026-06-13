from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from langchain_core.documents import Document

from app.core.config import get_settings


TOKEN_RE = re.compile(r"[A-Za-z0-9_./:-]+|[\u4e00-\u9fff]")


@dataclass
class SearchHit:
    content: str
    score: float
    metadata: dict[str, Any]


class QuantizedHashVectorIndex:
    """Local demo vector store: hashing embeddings + int8 quantized JSON."""

    def __init__(self, index_path: Path | None = None, dim: int = 384) -> None:
        settings = get_settings()
        self.index_path = index_path or settings.vector_index_path
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        self.dim = dim
        self.documents: list[Document] = []
        self.vectors: list[np.ndarray] = []
        self.meta: dict[str, Any] = {}

    def tokenize(self, text: str) -> list[str]:
        return [token.lower() for token in TOKEN_RE.findall(text)]

    def embed(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        for token in self.tokenize(text):
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            value = int.from_bytes(digest, "little", signed=False)
            idx = value % self.dim
            sign = 1.0 if (value >> 8) & 1 else -1.0
            vec[idx] += sign
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
        return vec

    def quantize(self, vec: np.ndarray) -> list[int]:
        return np.clip(np.round(vec * 127), -127, 127).astype(np.int8).tolist()

    def dequantize(self, qvec: list[int]) -> np.ndarray:
        vec = np.array(qvec, dtype=np.float32) / 127.0
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 0 else vec

    def add_documents(self, documents: list[Document], meta: dict[str, Any] | None = None) -> None:
        for doc in documents:
            self.documents.append(doc)
            self.vectors.append(self.embed(doc.page_content))
        if meta:
            self.meta.update(meta)
        self.persist()

    def persist(self) -> None:
        settings = get_settings()
        payload = {
            "dim": self.dim,
            "store_type": "hash_embedding_int8_quantized",
            "embedding_provider": settings.embedding_provider,
            "embedding_model": settings.embedding_model,
            "meta": self.meta,
            "documents": [
                {"page_content": doc.page_content, "metadata": doc.metadata, "vector": self.quantize(vec)}
                for doc, vec in zip(self.documents, self.vectors)
            ],
        }
        self.index_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    def load(self) -> bool:
        if not self.index_path.exists():
            return False
        payload = json.loads(self.index_path.read_text(encoding="utf-8"))
        self.dim = int(payload.get("dim", self.dim))
        self.meta = payload.get("meta", {})
        self.documents = []
        self.vectors = []
        for item in payload.get("documents", []):
            self.documents.append(Document(page_content=item["page_content"], metadata=item.get("metadata", {})))
            self.vectors.append(self.dequantize(item["vector"]))
        return True

    def search(self, query: str, top_k: int = 4, tags: list[str] | None = None) -> list[SearchHit]:
        if not self.documents:
            self.load()
        wanted = {tag.lower() for tag in tags or []}
        query_text = query.lower()
        query_tokens = set(self.tokenize(query))
        query_functions = {token for token in query_tokens if re.fullmatch(r"[a-z_][a-z0-9_]*", token)}
        wants_node = any(word in query_text for word in ["节点", "node", "sop", "dop", "lop", "pop", "copy to points", "box"])
        query_vec = self.embed(query)
        hits: list[SearchHit] = []
        for doc, vec in zip(self.documents, self.vectors):
            doc_tags = {str(tag).lower() for tag in doc.metadata.get("tags", [])}
            if wanted and doc_tags.isdisjoint(wanted):
                continue
            vector_score = float(np.dot(query_vec, vec))
            if math.isnan(vector_score):
                continue

            aliases = {str(alias).lower() for alias in doc.metadata.get("aliases", [])}
            title = str(doc.metadata.get("title", "")).lower()
            source_url = str(doc.metadata.get("source_url", "")).lower()
            doc_text = f"{title} {' '.join(aliases)} {doc.page_content}".lower()
            doc_tokens = set(self.tokenize(doc_text))
            overlap = len(query_tokens & doc_tokens) / max(len(query_tokens), 1)

            boost = 0.0
            for fn in query_functions:
                if fn in aliases:
                    boost = max(boost, 2.0)
                elif any(fn in alias or alias in fn for alias in aliases):
                    boost = max(boost, 0.55)
            if title and title in query_text:
                boost = max(boost, 2.4)
            for alias in aliases:
                if " " in alias and alias in query_text:
                    boost = max(boost, 2.4)
            if wants_node and "/nodes/" in source_url:
                boost += 1.25
            if wants_node and "/vex/functions/" in source_url and not any(alias in query_text for alias in aliases):
                boost -= 0.9

            score = vector_score * 0.35 + overlap * 0.65 + boost
            if score > 0.04:
                hits.append(SearchHit(content=doc.page_content, score=score, metadata=doc.metadata))
        return sorted(hits, key=lambda hit: hit.score, reverse=True)[:top_k]


class KnowledgeBaseService:
    def __init__(self, index: QuantizedHashVectorIndex | None = None) -> None:
        self.index = index or QuantizedHashVectorIndex()

    def bootstrap(self) -> None:
        docs = self._default_documents()
        knowledge_dir = Path("data/knowledge")
        if knowledge_dir.exists():
            for path in knowledge_dir.glob("*.md"):
                docs.extend(self._documents_from_text(path.stem, path.read_text(encoding="utf-8"), ["local"], str(path)))
        self.index.documents = []
        self.index.vectors = []
        self.index.meta = {"bootstrap": "builtin_notes"}
        self.index.add_documents(docs)

    def ensure_loaded(self) -> None:
        if not self.index.documents and not self.index.load():
            self.bootstrap()

    def search(self, query: str, top_k: int = 4, tags: list[str] | None = None) -> list[dict[str, Any]]:
        self.ensure_loaded()
        return [
            {"content": hit.content, "score": round(hit.score, 4), "metadata": hit.metadata}
            for hit in self.index.search(query, top_k=top_k, tags=tags)
        ]

    def stats(self) -> dict[str, Any]:
        self.ensure_loaded()
        sources = Counter(doc.metadata.get("source", "unknown") for doc in self.index.documents)
        tags = Counter(tag for doc in self.index.documents for tag in doc.metadata.get("tags", []))
        doc_types = Counter(doc.metadata.get("doc_type", "note") for doc in self.index.documents)
        settings = get_settings()
        return {
            "chunks": len(self.index.documents),
            "sources": dict(sources.most_common()),
            "tags": dict(tags.most_common()),
            "doc_types": dict(doc_types.most_common()),
            "embedding_provider": settings.embedding_provider,
            "embedding_model": settings.embedding_model,
            "vector_store": "hash_embedding_int8_quantized",
            "index_path": str(self.index.index_path),
            "meta": self.index.meta,
        }

    def ingest_text(self, title: str, text: str, tags: list[str] | None = None) -> dict[str, Any]:
        self.ensure_loaded()
        docs = self._documents_from_text(title, text, tags or ["local"], "api_ingest")
        self.index.add_documents(docs)
        return {"title": title, "chunks": len(docs), "index_path": str(self.index.index_path)}

    def ingest_file(self, filename: str, text: str, tags: list[str] | None = None) -> dict[str, Any]:
        title = Path(filename).stem
        self.ensure_loaded()
        docs = self._documents_from_text(title, text, tags or ["upload"], filename)
        self.index.add_documents(docs)
        return {"title": title, "filename": filename, "chunks": len(docs), "index_path": str(self.index.index_path)}

    def _documents_from_text(
        self,
        title: str,
        text: str,
        tags: list[str],
        source: str,
        metadata: dict[str, Any] | None = None,
    ) -> list[Document]:
        chunks = self._chunk_text(text)
        clean_tags = sorted({tag.strip() for tag in tags if tag and tag.strip()})
        base_metadata = metadata or {}
        aliases = sorted(
            {
                *[str(alias).strip() for alias in base_metadata.get("aliases", []) if str(alias).strip()],
                *re.findall(r"\b[a-zA-Z_][a-zA-Z0-9_]{2,}\b", title),
            }
        )
        return [
            Document(
                page_content=f"# {title}\n\n{chunk}",
                metadata={
                    "source": source,
                    "title": title,
                    "tags": clean_tags,
                    "chunk": index + 1,
                    "total_chunks": len(chunks),
                    **base_metadata,
                    "aliases": aliases,
                },
            )
            for index, chunk in enumerate(chunks)
        ]

    def _chunk_text(self, text: str, chunk_size: int = 900, overlap: int = 120) -> list[str]:
        normalized = re.sub(r"\n{3,}", "\n\n", text.strip())
        if not normalized:
            return ["空文档。"]
        chunks: list[str] = []
        start = 0
        while start < len(normalized):
            end = min(start + chunk_size, len(normalized))
            chunks.append(normalized[start:end].strip())
            if end == len(normalized):
                break
            start = max(end - overlap, start + 1)
        return chunks

    def _default_documents(self) -> list[Document]:
        seeds = [
            (
                "Solver SOP 生长动画",
                "Solver SOP 会把上一帧的几何带入当前帧，适合做属性累积、生长、扩散和侵蚀。常见流程是先创建 growth 或 mask 属性，在 Solver 内用 Attribute Wrangle 根据邻居、距离场或碰撞区域更新属性，再用 Blast、Color、PolyExtrude 或 VDB 节点表现结果。排查重点是上一帧输入是否接对、属性是否在反馈链路中保留、初始帧是否有种子点。",
                ["SOP"],
                ["solver", "growth"],
            ),
            (
                "Attribute Wrangle 运行域",
                "Attribute Wrangle 的 Run Over 决定 VEX 代码逐点、逐面、逐顶点还是只运行一次。Point 适合处理 P、Cd、N、v、pscale；Primitive 适合处理面组、材质路径和面积；Detail 适合创建全局数组、统计和控制参数。读取其他域属性时使用 point、prim、vertex、detail 等函数，写入时注意 setpointattrib、setprimattrib 的模式。",
                ["SOP", "VEX"],
                ["wrangle", "point", "prim", "detail"],
            ),
            (
                "Karma 黑屏排查",
                "Karma 渲染黑屏通常从相机、灯光、材质、Render Settings、对象可见性和 USD 绑定顺序排查。先确认相机指向、曝光和分辨率，再确认场景中有可渲染的几何和灯光；Solaris 中还要检查 Render Geometry Settings、Material Library、Assign Material、Render Product 和 Collection 过滤是否正确。",
                ["Karma", "Solaris", "LOP"],
                ["karma", "render", "black"],
            ),
            (
                "Vellum 穿模排查",
                "Vellum cloth 或 softbody 穿模时，优先检查碰撞体厚度、碰撞几何的拓扑和法线、Substeps、Constraint Iterations、Collision Passes、Thickness、Rest Length Scale 和速度是否过大。高速运动可以增加子步、缓存碰撞体、提高碰撞精度，必要时给碰撞体加 PolyDoctor、VDB 或 Remesh 清理。",
                ["DOP", "Vellum"],
                ["vellum", "collision", "cloth"],
            ),
        ]
        docs: list[Document] = []
        for title, body, tags, aliases in seeds:
            docs.extend(
                self._documents_from_text(
                    title,
                    body,
                    tags,
                    "builtin_houdini_notes",
                    {"aliases": aliases, "doc_type": "builtin_note"},
                )
            )
        return docs
