from __future__ import annotations

import json
import re
from typing import Any

from langchain_core.tools import StructuredTool

from app.core.llm import LLMClient
from app.core.prompts import INTENT_PROMPT, SALES_ASSISTANT_PROMPT
from app.domain.models import ChatRequest, ChatResponse, Intent
from app.services.knowledge_base import KnowledgeBaseService


class HoudiniAssistantOrchestrator:
    def __init__(self, kb: KnowledgeBaseService | None = None, llm: LLMClient | None = None) -> None:
        self.kb = kb or KnowledgeBaseService()
        self.llm = llm or LLMClient()
        self.tools = self._build_tools()

    def _build_tools(self) -> list[StructuredTool]:
        return [
            StructuredTool.from_function(
                name="search_houdini_knowledge",
                func=lambda query: self.kb.search(query, top_k=5),
                description="检索本地 Houdini RAG 知识库，包含 SideFX 官方文档、本地笔记和上传资料。",
            )
        ]

    def detect_intent(self, message: str) -> tuple[Intent, float, dict[str, Any]]:
        fallback = self._rule_intent(message)
        if fallback["intent"] != Intent.general.value:
            return Intent(fallback["intent"]), float(fallback["confidence"]), fallback["entities"]
        prompt = INTENT_PROMPT.format_messages(message=message)
        data = self.llm.invoke_json(prompt, fallback=fallback)
        try:
            intent = Intent(data.get("intent", fallback["intent"]))
        except ValueError:
            intent = Intent.general
        return intent, float(data.get("confidence", fallback["confidence"])), data.get("entities", {})

    def handle_chat(self, request: ChatRequest) -> ChatResponse:
        intent, confidence, _ = self.detect_intent(request.message)
        called_tools = ["search_houdini_knowledge"]
        knowledge = self.kb.search(request.message, top_k=5, tags=request.tags)
        answer = self._generate_answer(request.message, knowledge, called_tools)
        return ChatResponse(
            intent=intent,
            confidence=round(confidence, 2),
            answer=answer,
            called_tools=called_tools,
            next_actions=self._next_actions(intent, knowledge),
            knowledge=knowledge,
        )

    def system_blueprint(self) -> dict[str, Any]:
        return {
            "positioning": "面向 Houdini 学习者、技术美术和 FX 制作者的本地 RAG 问答助手。",
            "business_goals": [
                "把 SideFX 官方 Houdini 文档和个人笔记写入本地向量库。",
                "围绕 SOP、DOP、LOP、VEX、Karma、Solaris 等模块提供可执行问答。",
                "在回答后展示命中的来源片段，方便面试演示和复核。",
            ],
            "modules": [
                {"name": "Ask", "detail": "Houdini 技术问答、节点思路、排错步骤和代码示例。", "api": "/api/chat"},
                {"name": "Knowledge", "detail": "本地向量库检索，返回来源、标签、相似度和片段。", "api": "/api/kb/search"},
                {"name": "Upload", "detail": "上传 .md/.txt 笔记，自动切片并写入知识库。", "api": "/api/kb/upload"},
                {"name": "Stats", "detail": "查看官方文档入库规模、模块覆盖和 embedding 配置。", "api": "/api/kb/stats"},
            ],
            "demo_scenarios": [
                "Copy to Points 节点怎么用？",
                "pointattrib 函数怎么用？",
                "Vellum cloth 穿模怎么排查？",
                "Karma 渲染黑屏应该怎么排查？",
            ],
        }

    def _generate_answer(self, message: str, knowledge: list[dict[str, Any]], called_tools: list[str]) -> str:
        fallback = self._fallback_answer(message, knowledge)
        prompt = SALES_ASSISTANT_PROMPT.format_messages(
            message=message,
            knowledge=json.dumps(knowledge, ensure_ascii=False),
            tools=", ".join(called_tools),
        )
        return self.llm.invoke(prompt, fallback=fallback)

    def _rule_intent(self, message: str) -> dict[str, Any]:
        text = message.lower()
        mapping = [
            (Intent.vex_help, ["vex", "wrangle", "pointattrib", "addpointattrib", "setpointattrib", "addattrib", "point(", "prim(", "@ptnum", "@primnum", "函数", "代码"]),
            (Intent.troubleshooting, ["报错", "debug", "排查", "黑屏", "噪点", "穿模", "collision", "vellum"]),
            (Intent.node_lookup, ["sop", "dop", "pop", "lop", "karma", "solaris", "节点", "node", "copy to points", "box"]),
            (Intent.houdini_qa, ["houdini", "solver", "attribute", "vdb", "usd", "materialx"]),
        ]
        for intent, keywords in mapping:
            if any(keyword in text for keyword in keywords):
                return {"intent": intent.value, "confidence": 0.9, "entities": {}, "reason": "关键词规则命中"}
        return {"intent": Intent.general.value, "confidence": 0.62, "entities": {}, "reason": "通用 Houdini 问答"}

    def _fallback_answer(self, message: str, knowledge: list[dict[str, Any]]) -> str:
        if not knowledge:
            return "\n".join(
                [
                    "## 回答",
                    f"本地知识库暂时没有命中“{message}”的相关条目。",
                    "",
                    "建议先补充对应的 SideFX 官方文档页面或自己的学习笔记，再重新提问。当前回答不会假装已经检索到资料。",
                ]
            )

        if self._looks_like_function_question(message, knowledge):
            return self._fallback_function_answer(knowledge)

        titles = [hit.get("metadata", {}).get("title", "知识片段") for hit in knowledge[:3]]
        lines = [
            "## 回答",
            f"我先检索了本地 Houdini 知识库。针对“{message}”，最相关的片段来自：{', '.join(titles)}。",
            "",
            "### 建议思路",
            "1. 先在一个最小节点网络里复现问题，确认输入几何、属性、时间反馈或渲染设置是否正确。",
            "2. 打开 Geometry Spreadsheet 或 Scene Graph Tree，检查关键属性、路径、材质绑定和可见性。",
            "3. 如果涉及模拟，优先检查碰撞体、Substeps、Constraint Iterations、缓存和速度尺度。",
            "4. 如果涉及渲染，优先检查相机、灯光、材质、Render Settings、对象 visibility 和 USD 绑定顺序。",
            "",
            "### 命中的知识片段",
        ]
        for hit in knowledge[:3]:
            meta = hit.get("metadata", {})
            body = re.sub(r"^# .+?\n+", "", hit.get("content", ""), flags=re.S).strip()
            lines.append(f"- {meta.get('title', '知识片段')}：{body[:260]}")
        return "\n".join(lines)

    def _looks_like_function_question(self, message: str, knowledge: list[dict[str, Any]]) -> bool:
        text = message.lower()
        if "函数" in text or re.search(r"\b[a-z_][a-z0-9_]+\b", text):
            return any("Function" in hit.get("metadata", {}).get("tags", []) for hit in knowledge)
        return False

    def _fallback_function_answer(self, knowledge: list[dict[str, Any]]) -> str:
        primary = knowledge[0]
        meta = primary.get("metadata", {})
        title = meta.get("title", "相关 VEX 函数")
        lines = [
            "## 回答",
            f"这个问题优先参考本地知识库命中的“{title}”。",
            "",
            "### 关键资料",
        ]
        for hit in knowledge[:3]:
            hit_meta = hit.get("metadata", {})
            body = re.sub(r"^# .+?\n+", "", hit.get("content", ""), flags=re.S).strip()
            lines.append(f"- {hit_meta.get('title', '知识片段')}：{body[:320]}")
        lines.extend(
            [
                "",
                "### 使用建议",
                "1. 先确认它是读取函数、创建函数还是写入函数。",
                "2. 在 Attribute Wrangle 里写一个最小示例，只验证一个属性。",
                "3. 用 Geometry Spreadsheet 检查属性是否存在、类型是否正确、值是否写到了预期元素上。",
                "4. 如果还不确定，打开右侧来源链接回到 SideFX 官方页面复核。",
            ]
        )
        return "\n".join(lines)

    def _next_actions(self, intent: Intent, knowledge: list[dict[str, Any]]) -> list[str]:
        if not knowledge:
            return ["上传相关 .md/.txt 笔记", "重新运行 SideFX 官方文档入库脚本"]
        mapping = {
            Intent.vex_help: ["复制最小 VEX 示例到 Attribute Wrangle 验证", "检查属性域和返回类型"],
            Intent.node_lookup: ["在 Houdini 中搭一个最小节点链路", "对照来源页面检查关键参数"],
            Intent.troubleshooting: ["先复现最小问题场景", "逐项检查输入、属性、缓存和可见性"],
            Intent.houdini_qa: ["查看右侧命中来源", "把自己的制作笔记上传补充到知识库"],
            Intent.general: ["继续追问具体节点、报错或参数名"],
        }
        return mapping.get(intent, mapping[Intent.general])
