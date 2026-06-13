const state = {
  health: null,
  blueprint: null,
  stats: null,
  activeTag: "",
  selectedFile: null,
};

const api = async (path, options = {}) => {
  const response = await fetch(path, {
    headers: options.body instanceof FormData ? undefined : { "Content-Type": "application/json" },
    ...options,
  });
  if (!response.ok) {
    const text = await response.text();
    throw new Error(text || response.statusText);
  }
  return response.json();
};

const escapeHtml = (value) =>
  String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");

const markdownLite = (value) =>
  escapeHtml(value)
    .replace(/^### (.*)$/gm, "<strong>$1</strong>")
    .replace(/^## (.*)$/gm, "<strong>$1</strong>")
    .replace(/^# (.*)$/gm, "<strong>$1</strong>")
    .replace(/```([\s\S]*?)```/g, "<pre><code>$1</code></pre>")
    .replace(/\n/g, "<br>");

function activateIcons() {
  if (window.lucide) window.lucide.createIcons();
}

function toast(message, type = "success") {
  const host = document.getElementById("toastHost");
  const node = document.createElement("div");
  node.className = `toast ${type}`;
  node.textContent = message;
  host.appendChild(node);
  setTimeout(() => node.remove(), 3600);
}

async function withBusy(button, busyText, task) {
  const oldHtml = button.innerHTML;
  button.disabled = true;
  button.innerHTML = `<span>${busyText}</span>`;
  try {
    return await task();
  } catch (error) {
    toast(error.message || "操作失败", "error");
    throw error;
  } finally {
    button.disabled = false;
    button.innerHTML = oldHtml;
    activateIcons();
  }
}

async function bootstrap() {
  await Promise.all([loadHealth(), loadBlueprint(), loadStats()]);
  renderScenarioButtons();
  appendMessage(
    "ai",
    markdownLite("## 回答\n欢迎使用 Houdini RAG Assistant。可以直接问 SOP、DOP、VEX、Karma、Solaris，也可以把自己的 .md/.txt 笔记上传进本地知识库。")
  );
  await searchKb();
  activateIcons();
}

async function loadHealth() {
  state.health = await api("/health");
  const model = state.health.llm_model || "DeepSeek";
  document.getElementById("healthStatus").textContent = state.health.llm_configured ? "DeepSeek 已连接" : "本地兜底运行";
  document.getElementById("modelStatus").textContent = state.health.llm_configured ? model : "本地兜底";
  document.getElementById("healthDot").classList.add("ok");
}

async function loadBlueprint() {
  state.blueprint = await api("/api/system/blueprint");
  document.getElementById("platformPositioning").textContent = state.blueprint.positioning;
}

async function loadStats() {
  state.stats = await api("/api/kb/stats");
  const meta = state.stats.meta || {};
  const sections = meta.section_page_counts || {};
  const pageCount = meta.official_pages || 0;
  const sectionText = ["sop", "dop", "lop", "vex", "solaris", "hom"]
    .map((key) => `${key.toUpperCase()}: ${sections[key] || 0}`)
    .join(" / ");
  document.getElementById("kbStats").innerHTML = `
    <strong>官方文档 ${escapeHtml(pageCount)} 页 · ${escapeHtml(state.stats.chunks)} 个片段</strong>
    <span>${escapeHtml(sectionText)}</span>
    <small>Embedding: ${escapeHtml(state.stats.embedding_provider)} / ${escapeHtml(state.stats.embedding_model)}</small>
  `;
}

function renderScenarioButtons() {
  const scenarios = state.blueprint.demo_scenarios;
  document.getElementById("scenarioButtons").innerHTML = scenarios
    .map((scenario) => `<button class="prompt-chip" data-prompt="${escapeHtml(scenario)}">${escapeHtml(scenario)}</button>`)
    .join("");
}

function appendMessage(role, html, metaHtml = "") {
  const node = document.createElement("div");
  node.className = `message ${role}`;
  node.innerHTML = `${html}${metaHtml}`;
  const log = document.getElementById("chatLog");
  log.appendChild(node);
  log.scrollTop = log.scrollHeight;
  return node;
}

function selectedTags() {
  return state.activeTag ? [state.activeTag] : [];
}

function sourceCard(hit) {
  const metadata = hit.metadata || {};
  const tags = metadata.tags || [];
  const sourceLink = metadata.source_url
    ? `<a href="${escapeHtml(metadata.source_url)}" target="_blank" rel="noreferrer">官方文档</a>`
    : `<small>${escapeHtml(metadata.source || "")} #${escapeHtml(metadata.chunk || 1)}</small>`;
  return `<article class="source-card">
    <div>
      <strong>${escapeHtml(metadata.title || metadata.source || "Houdini 笔记")}</strong>
      <span class="score">${escapeHtml(hit.score)}</span>
    </div>
    <p>${escapeHtml(hit.content).slice(0, 360)}</p>
    <footer>
      ${tags.map((tag) => `<span class="mini-tag">${escapeHtml(tag)}</span>`).join("")}
      ${sourceLink}
    </footer>
  </article>`;
}

async function sendChat() {
  const input = document.getElementById("chatInput");
  const message = input.value.trim();
  if (!message) {
    toast("先输入一个 Houdini 问题", "error");
    return;
  }
  appendMessage("user", escapeHtml(message));
  input.value = "";
  const loading = appendMessage("ai loading", "正在检索本地 Houdini 知识库...");
  const result = await api("/api/chat", {
    method: "POST",
    body: JSON.stringify({ message, tags: selectedTags() }),
  });
  loading.remove();
  const meta = `<div class="meta-row">
    <span class="mini-tag">意图：${escapeHtml(result.intent)}</span>
    <span class="mini-tag">置信度：${escapeHtml(result.confidence)}</span>
    ${result.called_tools.map((tool) => `<span class="mini-tag">${escapeHtml(tool)}</span>`).join("")}
  </div>
  <ol class="action-list">${result.next_actions.map((action) => `<li>${escapeHtml(action)}</li>`).join("")}</ol>`;
  appendMessage("ai", markdownLite(result.answer), meta);
  renderSources(result.knowledge);
  document.getElementById("kbQuery").value = message;
}

async function searchKb() {
  const query = document.getElementById("kbQuery").value.trim() || document.getElementById("quickSearch").value.trim();
  if (!query) return;
  const hits = await api("/api/kb/search", {
    method: "POST",
    body: JSON.stringify({ query, top_k: 6, tags: selectedTags() }),
  });
  renderSources(hits);
}

function renderSources(hits) {
  const box = document.getElementById("kbResults");
  box.innerHTML = hits.length ? hits.map(sourceCard).join("") : `<div class="empty-state">暂未命中知识片段。</div>`;
}

function estimateChunks(text) {
  return Math.max(1, Math.ceil((text || "").trim().length / 780));
}

async function handleFile(file) {
  if (!file) return;
  if (!/\.(md|txt)$/i.test(file.name)) {
    toast("当前只支持 .md 或 .txt", "error");
    return;
  }
  state.selectedFile = file;
  const text = await file.text();
  document.getElementById("selectedFile").textContent = file.name;
  document.getElementById("chunkStatus").textContent = `${estimateChunks(text)} 个片段待写入`;
  document.getElementById("uploadProgress").style.width = "45%";
}

function uploadTags() {
  return [...document.querySelectorAll(".upload-tags input:checked")].map((item) => item.value);
}

async function uploadKb() {
  if (!state.selectedFile) {
    toast("先选择一份 .md 或 .txt 笔记", "error");
    return;
  }
  const form = new FormData();
  form.append("file", state.selectedFile);
  form.append("tags", uploadTags().join(","));
  const result = await api("/api/kb/upload", { method: "POST", body: form });
  document.getElementById("uploadProgress").style.width = "100%";
  document.getElementById("chunkStatus").textContent = `${result.chunks} 个片段已写入`;
  document.getElementById("kbIngestResult").innerHTML = `
    <strong>写入成功</strong>
    <p>${escapeHtml(result.filename)} -> ${escapeHtml(result.chunks)} 个片段</p>
    <small>${escapeHtml(result.index_path)}</small>`;
  toast("本地 Houdini 笔记已写入知识库", "success");
  document.getElementById("kbQuery").value = result.title;
  await loadStats();
  await searchKb();
}

function bindEvents() {
  document.querySelectorAll(".nav-item").forEach((button) => {
    button.addEventListener("click", () => {
      document.querySelectorAll(".nav-item").forEach((item) => item.classList.remove("active"));
      button.classList.add("active");
      if (button.dataset.mode === "Upload") {
        document.getElementById("uploadPanel").scrollIntoView({ behavior: "smooth", block: "center" });
      }
      if (button.dataset.mode === "VEX") setTag("VEX");
      if (button.dataset.mode === "Nodes") setTag("SOP");
    });
  });

  document.querySelectorAll(".tag-filter").forEach((button) => {
    button.addEventListener("click", () => setTag(button.dataset.tag));
  });

  document.body.addEventListener("click", (event) => {
    const prompt = event.target.closest(".prompt-chip");
    if (prompt) {
      document.getElementById("chatInput").value = prompt.dataset.prompt;
      document.getElementById("chatInput").focus();
    }
  });

  document.getElementById("sendChat").addEventListener("click", (event) =>
    withBusy(event.currentTarget, "思考中", sendChat)
  );
  document.getElementById("chatInput").addEventListener("keydown", (event) => {
    if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) document.getElementById("sendChat").click();
  });
  document.getElementById("clearChat").addEventListener("click", () => {
    document.getElementById("chatLog").innerHTML = "";
  });
  document.getElementById("searchKb").addEventListener("click", (event) =>
    withBusy(event.currentTarget, "检索中", searchKb)
  );
  document.getElementById("quickSearch").addEventListener("keydown", (event) => {
    if (event.key === "Enter") {
      document.getElementById("kbQuery").value = event.currentTarget.value;
      searchKb();
    }
  });
  document.getElementById("uploadKb").addEventListener("click", (event) =>
    withBusy(event.currentTarget, "写入中", uploadKb)
  );

  const input = document.getElementById("fileInput");
  const dropZone = document.getElementById("dropZone");
  input.addEventListener("change", (event) => handleFile(event.target.files[0]));
  dropZone.addEventListener("dragover", (event) => {
    event.preventDefault();
    dropZone.classList.add("dragging");
  });
  dropZone.addEventListener("dragleave", () => dropZone.classList.remove("dragging"));
  dropZone.addEventListener("drop", (event) => {
    event.preventDefault();
    dropZone.classList.remove("dragging");
    handleFile(event.dataTransfer.files[0]);
  });
}

function setTag(tag) {
  state.activeTag = tag || "";
  document.querySelectorAll(".tag-filter").forEach((item) => item.classList.toggle("active", item.dataset.tag === state.activeTag));
  toast(state.activeTag ? `筛选：${state.activeTag}` : "筛选：全部");
  searchKb();
}

bindEvents();
bootstrap().catch((error) => {
  document.getElementById("healthStatus").textContent = "离线";
  toast(error.message || "初始化失败", "error");
  console.error(error);
});
