from __future__ import annotations

import argparse
import html
import json
import re
import sys
import time
from collections import Counter, deque
from datetime import datetime
from html.parser import HTMLParser
from pathlib import Path
from typing import Any
from urllib.parse import urldefrag, urljoin, urlparse

import requests
from langchain_core.documents import Document

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.services.knowledge_base import KnowledgeBaseService


DEFAULT_START_URLS = [
    "https://www.sidefx.com/docs/houdini/",
    "https://www.sidefx.com/docs/houdini/vex/functions/index.html",
    "https://www.sidefx.com/docs/houdini/nodes/sop/index.html",
    "https://www.sidefx.com/docs/houdini/nodes/dop/index.html",
    "https://www.sidefx.com/docs/houdini/nodes/pop/index.html",
    "https://www.sidefx.com/docs/houdini/nodes/lop/index.html",
    "https://www.sidefx.com/docs/houdini/solaris/index.html",
    "https://www.sidefx.com/docs/houdini/hom/index.html",
    "https://www.sidefx.com/docs/houdini/render/index.html",
    "https://www.sidefx.com/docs/houdini/dyno/index.html",
]

PRIORITY_URLS = [
    "https://www.sidefx.com/docs/houdini/nodes/sop/copytopoints.html",
    "https://www.sidefx.com/docs/houdini/nodes/sop/attribwrangle.html",
    "https://www.sidefx.com/docs/houdini/nodes/sop/box.html",
    "https://www.sidefx.com/docs/houdini/nodes/sop/solver.html",
    "https://www.sidefx.com/docs/houdini/nodes/sop/vellumconstraints.html",
    "https://www.sidefx.com/docs/houdini/nodes/dop/vellumsolver.html",
    "https://www.sidefx.com/docs/houdini/nodes/dop/rbdsolver.html",
    "https://www.sidefx.com/docs/houdini/nodes/lop/karmarendersettings.html",
    "https://www.sidefx.com/docs/houdini/nodes/lop/materiallibrary.html",
    "https://www.sidefx.com/docs/houdini/solaris/index.html",
    "https://www.sidefx.com/docs/houdini/vex/functions/pointattrib.html",
    "https://www.sidefx.com/docs/houdini/vex/functions/setpointattrib.html",
    "https://www.sidefx.com/docs/houdini/vex/functions/addpointattrib.html",
]

DEFAULT_SECTION_LIMITS = {
    "root": 160,
    "vex": 260,
    "sop": 360,
    "dop": 240,
    "pop": 120,
    "lop": 260,
    "solaris": 180,
    "hom": 180,
    "render": 120,
    "cop": 120,
    "obj": 80,
    "other": 120,
}

USER_AGENT = "HoudiniRAGAssistant/1.0 local interview demo"
SKIP_EXTENSIONS = (
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".webp",
    ".svg",
    ".css",
    ".js",
    ".zip",
    ".hip",
    ".hipnc",
    ".pdf",
    ".mp4",
    ".mov",
)


def log(message: str) -> None:
    safe = message.encode(sys.stdout.encoding or "utf-8", errors="replace").decode(sys.stdout.encoding or "utf-8")
    print(safe, flush=True)


class SidefxDocParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self.links: list[str] = []
        self.title_parts: list[str] = []
        self.text_parts: list[str] = []
        self._tag_stack: list[str] = []
        self._skip_depth = 0
        self._in_title = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attrs_dict = {key.lower(): value or "" for key, value in attrs}
        tag = tag.lower()
        self._tag_stack.append(tag)
        if tag in {"script", "style", "noscript"}:
            self._skip_depth += 1
        if tag == "title":
            self._in_title = True
        if tag == "a" and attrs_dict.get("href"):
            self.links.append(attrs_dict["href"])
        if self._skip_depth:
            return
        if tag in {"h1", "h2", "h3", "h4", "p", "li", "dt", "dd", "tr"}:
            self.text_parts.append("\n")
        if tag == "pre":
            self.text_parts.append("\n```text\n")
        if tag == "code" and "pre" not in self._tag_stack:
            self.text_parts.append(" `")

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag == "title":
            self._in_title = False
        if self._skip_depth and tag in {"script", "style", "noscript"}:
            self._skip_depth -= 1
        if not self._skip_depth:
            if tag in {"h1", "h2", "h3", "h4", "p", "li", "dt", "dd", "tr"}:
                self.text_parts.append("\n")
            if tag == "pre":
                self.text_parts.append("\n```\n")
            if tag == "code" and "pre" not in self._tag_stack:
                self.text_parts.append("` ")
        if self._tag_stack:
            self._tag_stack.pop()

    def handle_data(self, data: str) -> None:
        if self._skip_depth:
            return
        text = html.unescape(data)
        if self._in_title:
            self.title_parts.append(text)
        self.text_parts.append(text)

    def title(self) -> str:
        title = clean_text(" ".join(self.title_parts))
        title = re.sub(r"\s*-\s*SideFX.*$", "", title, flags=re.I)
        title = re.sub(r"\s*\|\s*SideFX.*$", "", title, flags=re.I)
        return title

    def text(self) -> str:
        return clean_text("\n".join(self.text_parts))


def clean_text(value: str) -> str:
    value = html.unescape(value)
    value = value.replace("\xa0", " ")
    value = re.sub(r"[ \t]+", " ", value)
    value = re.sub(r"\n[ \t]+", "\n", value)
    value = re.sub(r"\n{3,}", "\n\n", value)
    return value.strip()


def normalize_url(url: str, base: str) -> str | None:
    url = urljoin(base, url)
    url, _ = urldefrag(url)
    parsed = urlparse(url)
    if parsed.netloc != "www.sidefx.com":
        return None
    if not parsed.path.startswith("/docs/houdini/"):
        return None
    if any(parsed.path.lower().endswith(ext) for ext in SKIP_EXTENSIONS):
        return None
    if "/_images/" in parsed.path or "/_static/" in parsed.path:
        return None
    return parsed.geturl()


def section_for_url(url: str) -> str:
    path = urlparse(url).path.lower()
    if "/vex/" in path:
        return "vex"
    if "/nodes/sop/" in path:
        return "sop"
    if "/nodes/dop/" in path:
        return "dop"
    if "/nodes/pop/" in path:
        return "pop"
    if "/nodes/lop/" in path:
        return "lop"
    if "/solaris/" in path:
        return "solaris"
    if "/hom/" in path:
        return "hom"
    if "/render/" in path or "karma" in path:
        return "render"
    if "/nodes/cop" in path:
        return "cop"
    if "/nodes/obj/" in path:
        return "obj"
    if path.rstrip("/") == "/docs/houdini":
        return "root"
    return "other"


def tags_for_url(url: str, title: str) -> list[str]:
    path = urlparse(url).path.lower()
    haystack = f"{path} {title.lower()}"
    tags = ["SideFX", "Official"]
    mapping = [
        ("VEX", ["/vex/", "vex", "wrangle"]),
        ("SOP", ["/nodes/sop/", " sop", "geometry"]),
        ("DOP", ["/nodes/dop/", "dop", "vellum", "rbd", "simulation"]),
        ("POP", ["/nodes/pop/", "pop", "particle"]),
        ("LOP", ["/nodes/lop/", "lop", "solaris", "usd"]),
        ("Karma", ["karma", "render"]),
        ("Solaris", ["solaris", "usd", "/nodes/lop/"]),
        ("HOM", ["/hom/", "python", "hou."]),
        ("COP", ["/nodes/cop"]),
        ("OBJ", ["/nodes/obj/"]),
        ("Function", ["/vex/functions/"]),
    ]
    for tag, needles in mapping:
        if any(needle in haystack for needle in needles):
            tags.append(tag)
    return sorted(set(tags))


def aliases_for_url(url: str, title: str) -> list[str]:
    path = urlparse(url).path
    stem = Path(path).stem
    aliases = set(re.findall(r"\b[A-Za-z_][A-Za-z0-9_]{2,}\b", title))
    if stem and stem not in {"index", "contents"}:
        aliases.add(stem)
        aliases.add(stem.replace("_", " "))
        aliases.add(stem.replace("-", " "))
    return sorted(alias for alias in aliases if alias)


def fetch_page(session: requests.Session, url: str, timeout: float) -> tuple[str, list[str], str]:
    response = session.get(url, timeout=timeout)
    response.raise_for_status()
    ctype = response.headers.get("content-type", "")
    if "text/html" not in ctype:
        return "", [], ""
    parser = SidefxDocParser()
    parser.feed(response.text)
    title = parser.title() or Path(urlparse(url).path).stem.replace("_", " ").replace("-", " ")
    return title, parser.links, parser.text()


def parse_section_limits(value: str | None) -> dict[str, int]:
    limits = dict(DEFAULT_SECTION_LIMITS)
    if not value:
        return limits
    for item in value.split(","):
        if not item.strip():
            continue
        key, raw = item.split("=", 1)
        limits[key.strip().lower()] = int(raw.strip())
    return limits


def crawl_docs(
    start_urls: list[str],
    section_limits: dict[str, int],
    delay: float,
    timeout: float,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})
    queues: dict[str, deque[str]] = {section: deque() for section in section_limits}
    queued: set[str] = set()
    seen: set[str] = set()
    pages: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()

    for url in [*PRIORITY_URLS, *start_urls]:
        normalized = normalize_url(url, url)
        if not normalized or normalized in queued:
            continue
        section = section_for_url(normalized)
        queues.setdefault(section, deque()).append(normalized)
        queued.add(normalized)

    section_order = list(section_limits)
    cursor = 0
    while any(queues.get(section) for section in section_order):
        section = section_order[cursor % len(section_order)]
        cursor += 1
        queue = queues.get(section)
        if not queue:
            continue
        if counts[section] >= section_limits.get(section, 0):
            queue.clear()
            continue

        url = queue.popleft()
        if url in seen:
            continue
        seen.add(url)

        try:
            title, links, text = fetch_page(session, url, timeout)
        except Exception as exc:
            log(f"[skip] {url} :: {type(exc).__name__}: {exc}")
            continue

        for link in links:
            normalized = normalize_url(link, url)
            if not normalized or normalized in seen or normalized in queued:
                continue
            link_section = section_for_url(normalized)
            if counts[link_section] >= section_limits.get(link_section, 0):
                continue
            queues.setdefault(link_section, deque()).append(normalized)
            queued.add(normalized)

        if len(text) < 240:
            continue

        page_section = section_for_url(url)
        counts[page_section] += 1
        pages.append({"url": url, "title": title, "text": text, "section": page_section})
        log(f"[{len(pages):04d}] {page_section.upper()} {title} :: {url}")
        if delay:
            time.sleep(delay)

    return pages, dict(counts)


def documents_from_pages(kb: KnowledgeBaseService, pages: list[dict[str, Any]]) -> list[Document]:
    docs: list[Document] = []
    for page in pages:
        title = page["title"]
        url = page["url"]
        tags = tags_for_url(url, title)
        metadata = {
            "source": "sidefx_official_docs",
            "source_url": url,
            "aliases": aliases_for_url(url, title),
            "doc_type": "official_docs",
            "section": page.get("section", section_for_url(url)),
        }
        docs.extend(kb._documents_from_text(title, page["text"], tags, "sidefx_official_docs", metadata))
    return docs


def main() -> None:
    parser = argparse.ArgumentParser(description="Crawl SideFX Houdini docs and build the local RAG index.")
    parser.add_argument("--start-url", action="append", dest="start_urls", help="Official SideFX docs entry URL. Can be repeated.")
    parser.add_argument("--delay", type=float, default=0.01)
    parser.add_argument("--timeout", type=float, default=20)
    parser.add_argument("--cache", default="data/sidefx_docs_cache.json")
    parser.add_argument("--use-cache", action="store_true")
    parser.add_argument(
        "--section-limits",
        default=None,
        help="Comma list like sop=300,dop=200,vex=220. Defaults are balanced for demo RAG.",
    )
    args = parser.parse_args()

    limits = parse_section_limits(args.section_limits)
    cache_path = Path(args.cache)
    if args.use_cache and cache_path.exists():
        pages = json.loads(cache_path.read_text(encoding="utf-8"))
        counts = dict(Counter(page.get("section", section_for_url(page["url"])) for page in pages))
    else:
        pages, counts = crawl_docs(args.start_urls or DEFAULT_START_URLS, limits, args.delay, args.timeout)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(pages, ensure_ascii=False), encoding="utf-8")

    kb = KnowledgeBaseService()
    docs = kb._default_documents()
    docs.extend(documents_from_pages(kb, pages))
    kb.index.documents = []
    kb.index.vectors = []
    kb.index.meta = {
        "data_source": "https://www.sidefx.com/docs/houdini/",
        "ingested_at": datetime.now().isoformat(timespec="seconds"),
        "official_pages": len(pages),
        "section_page_counts": counts,
    }
    kb.index.add_documents(docs)

    print(
        json.dumps(
            {
                "pages": len(pages),
                "sections": counts,
                "chunks": len(docs),
                "index_path": str(kb.index.index_path),
                "cache_path": str(cache_path),
                "embedding": "hash_embedding_int8_quantized",
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
