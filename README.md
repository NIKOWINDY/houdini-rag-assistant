# Houdini RAG Assistant

面向 Houdini 学习者、技术美术和 FX 制作者的本地 RAG 问答助手。项目使用 FastAPI、LangChain、DeepSeek OpenAI-Compatible API 和本地量化向量索引实现。

## 功能

1. Houdini 技术问答：支持 SOP、DOP、LOP、VEX、Karma、Solaris、Vellum、Solver SOP 等问题。
2. 官方文档 RAG：可抓取 SideFX 官方 Houdini 文档并写入本地向量库。
3. 本地知识上传：支持 `.md` 和 `.txt` 文件上传，自动切片并写入知识库。
4. 来源片段展示：回答后显示命中的官方文档片段、标签、相似度和链接。
5. DeepSeek 增强：配置 API Key 后生成更自然的中文回答；失败时使用本地兜底回答。

## 当前数据状态

当前已入库一版可展示的 SideFX 官方文档：

- 官方页面：541 页
- 知识片段：36,461 个 chunk
- 覆盖模块：SOP、DOP、LOP、VEX、Solaris、HOM、Karma、COP、OBJ、Render
- 数据源：https://www.sidefx.com/docs/houdini/

当前 Embedding：

- `EMBEDDING_PROVIDER=hash`
- `EMBEDDING_MODEL=hash_embedding_384`
- 不需要外部 Embedding API Key

说明：这是本地 hash embedding，适合离线演示和快速检索，但语义效果不如真实 embedding 模型。要升级为真实语义向量，需要接 OpenAI-compatible embedding、SiliconFlow、DashScope 或本地 embedding 服务。

## 运行

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

浏览器打开：

```text
http://127.0.0.1:8000
```

## DeepSeek 配置

在 `.env` 中配置：

```env
DEEPSEEK_API_KEY=你的 DeepSeek API Key
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_MODEL=deepseek-v4-pro
LLM_TIMEOUT_SECONDS=60
```

## 构建官方文档向量库

使用已缓存的官方文档重建索引：

```powershell
.\.venv\Scripts\python.exe scripts\ingest_sidefx_docs.py --use-cache --cache data\sidefx_docs_balanced_cache.json
```

重新抓取一版平衡覆盖的官方文档：

```powershell
.\.venv\Scripts\python.exe scripts\ingest_sidefx_docs.py --delay 0 --timeout 12 --cache data\sidefx_docs_balanced_cache.json --section-limits root=25,vex=80,sop=120,dop=80,pop=30,lop=80,solaris=45,hom=45,render=30,cop=20,obj=15,other=25
```

不要在官方文档入库后运行 `scripts/init_data.py`，它会把向量库重置成内置少量示例数据。

## 主要接口

- `POST /api/chat`：Houdini 问答入口。
- `POST /api/kb/search`：检索本地 Houdini 知识库。
- `GET /api/kb/stats`：查看知识库统计、来源和 embedding 配置。
- `POST /api/kb/ingest`：写入标题和文本形式的知识。
- `POST /api/kb/upload`：上传 `.md` 或 `.txt` 本地笔记。
- `GET /api/system/blueprint`：获取系统定位、模块和示例问题。

## 面试演示问题

- Copy to Points 节点怎么用？
- pointattrib 函数怎么用？
- Box SOP 节点怎么用？
- Karma 黑屏怎么排查？
- Solaris USD 是什么？
- Vellum cloth 穿模怎么办？
