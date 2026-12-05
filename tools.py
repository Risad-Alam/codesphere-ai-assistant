"""Agent tools for the Coding Club Agentic RAG Assistant.

Provides:
- ``search_club_knowledge``: Retrieves candidate chunks from the local Chroma
  vector store (``./chroma_db``) and reranks them with NVIDIA NIM
  (``nvidia/llama-3.2-nv-rerankqa-1b-v1``).
- ``web_search``: ``TavilySearchResults`` tool (``max_results=3``) for looking
  up current external documentation and technical references.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import html
import json
import logging
import os
import re
import threading
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.tools import BaseTool, tool
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings
# NVIDIARerank is unusable on NVIDIA cloud API (404/410); uncomment if using a self-hosted NIM:
# from langchain_nvidia_ai_endpoints import NVIDIARerank

load_dotenv()

logger = logging.getLogger(__name__)

CHROMA_DIR = Path("./chroma_db")
COLLECTION_NAME = "club_knowledge"
EMBEDDING_MODEL = "nvidia/nv-embedqa-e5-v5"
GEMINI_EMBEDDING_MODEL = "models/gemini-embedding-001"
EMBEDDING_META_FILE = "embedding_meta.json"
RERANK_MODEL = "nvidia/llama-3.2-nv-rerankqa-1b-v1"
INITIAL_TOP_K = 10
RERANK_TOP_N = 5


_vector_store_lock = threading.Lock()
_cached_vector_store: Chroma | None = None
_cached_store_key: tuple[Path, float | None] | None = None


def _load_embeddings() -> Embeddings:
    """Load the embedding function matching the persisted Chroma store."""
    meta_path = CHROMA_DIR / EMBEDDING_META_FILE
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("provider") == "nvidia":
            return NVIDIAEmbeddings(model=meta.get("model", EMBEDDING_MODEL))
        return GoogleGenerativeAIEmbeddings(
            model=meta.get("model", GEMINI_EMBEDDING_MODEL)
        )

    return GoogleGenerativeAIEmbeddings(model=GEMINI_EMBEDDING_MODEL)


def _get_vector_store() -> Chroma:
    """Load and cache the persisted Chroma vector store.

    Invalidates automatically if ``CHROMA_DIR`` or ``embedding_meta.json`` mtime changes.

    Raises:
        FileNotFoundError: If ``./chroma_db`` does not exist or is empty.
    """
    global _cached_vector_store, _cached_store_key

    if not CHROMA_DIR.exists() or not any(CHROMA_DIR.iterdir()):
        with _vector_store_lock:
            _cached_vector_store = None
            _cached_store_key = None
        raise FileNotFoundError(
            "Vector store not found. Run 'python ingest.py' first to index your club documents."
        )

    meta_path = CHROMA_DIR / EMBEDDING_META_FILE
    meta_mtime = meta_path.stat().st_mtime if meta_path.exists() else None
    cache_key = (CHROMA_DIR.resolve(), meta_mtime)

    with _vector_store_lock:
        if _cached_vector_store is not None and _cached_store_key == cache_key:
            return _cached_vector_store

        embeddings = _load_embeddings()
        store = Chroma(
            persist_directory=str(CHROMA_DIR),
            embedding_function=embeddings,
            collection_name=COLLECTION_NAME,
        )
        _cached_vector_store = store
        _cached_store_key = cache_key
        return store


def _format_documents(docs: list[Document]) -> str:
    """Format retrieved documents into a readable context string."""
    sections: list[str] = []
    for idx, doc in enumerate(docs, start=1):
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page")
        location = f"{source} (page {page + 1})" if isinstance(page, int) else source
        score = doc.metadata.get("relevance_score")
        score_str = f" | relevance: {score:.3f}" if isinstance(score, (int, float)) else ""
        sections.append(f"[{idx}] Source: {location}{score_str}\n{doc.page_content.strip()}")
    return "\n\n---\n\n".join(sections)


@tool
def search_club_knowledge(query: str) -> str:
    """Search the coding club's internal knowledge base (docs, guides, PDFs).

    Use this tool for questions about club policies, workshops, projects,
    onboarding, schedules, resources, or any club-specific documentation.

    Args:
        query: Natural-language search query describing what to look up.

    Returns:
        Formatted excerpts from the most relevant club documents, or an
        explanatory message if the knowledge base is unavailable or empty.
    """
    try:
        vector_store = _get_vector_store()
        retriever = vector_store.as_retriever(search_kwargs={"k": INITIAL_TOP_K})
        candidates: list[Document] = retriever.invoke(query)
    except FileNotFoundError as exc:
        logger.warning("Knowledge base missing: %s", exc)
        return "Club knowledge base not found. Please run 'python ingest.py' first to index club documents."
    except Exception:
        logger.exception("Error retrieving from Chroma vector store.")
        return "Failed to search the club knowledge base due to an internal error."

    if not candidates:
        return "No relevant club documents were found for that query."

    # NVIDIARerank (nvidia/llama-3.2-nv-rerankqa-1b-v1) is unavailable on NVIDIA cloud API (404/410).
    # Uncomment below if using a self-hosted NVIDIA NIM reranker:
    # try:
    #     reranker = NVIDIARerank(model=RERANK_MODEL, top_n=RERANK_TOP_N)
    #     reranked = list(reranker.compress_documents(documents=candidates, query=query))
    # except Exception as exc:
    #     logger.warning(
    #         "NVIDIARerank failed (%s); falling back to top vector search results.",
    #         exc,
    #     )
    #     reranked = candidates[:RERANK_TOP_N]

    reranked = candidates[:RERANK_TOP_N]
    return _format_documents(reranked)


def _sanitize_external_text(value: Any, max_len: int = 200, default: str = "") -> str:
    """Collapse newlines/control chars, neutralize markdown brackets, and cap length."""
    text = html.unescape(str(value)) if value is not None else ""
    text = re.sub(r"[\r\n\t\x00-\x1f\x7f]+", " ", text).strip()
    if not text:
        return default
    # Prevent breaking out of Markdown [title](url) links or injecting headings/code fences
    text = text.replace("[", "(").replace("]", ")").replace("`", "'")
    if len(text) > max_len:
        return text[: max_len - 3].rstrip() + "..."
    return text


def _sanitize_external_url(value: Any, max_len: int = 300) -> str:
    """Validate http(s) URL and strip characters that could break Markdown links."""
    if not isinstance(value, str):
        return ""
    cleaned = re.sub(r"[\s\x00-\x1f\x7f()<>]+", "", value.strip())
    if not cleaned or len(cleaned) > max_len:
        return ""
    parsed = urlparse(cleaned)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return ""
    return cleaned


def _fetch_stackoverflow(client: httpx.Client, query: str) -> str | None:
    """Fetch and sanitize StackOverflow search results."""
    try:
        so_resp = client.get(
            "https://api.stackexchange.com/2.3/search/advanced",
            params={
                "order": "desc",
                "sort": "relevance",
                "site": "stackoverflow",
                "q": query,
                "pagesize": 3,
            },
        )
        if so_resp.status_code == 200:
            items = so_resp.json().get("items", [])
            if items:
                so_lines = ["StackOverflow Results:"]
                for item in items:
                    title = _sanitize_external_text(item.get("title"), max_len=150, default="Untitled")
                    link = _sanitize_external_url(item.get("link"))
                    score = item.get("score", 0)
                    answered = "answered" if item.get("is_answered") else "unanswered"
                    label = f"[{title}]({link})" if link else title
                    so_lines.append(f"- {label} (score: {score}, {answered})")
                return "\n".join(so_lines)
    except Exception as exc:
        logger.warning("StackOverflow search failed: %s", exc)
    return None


def _fetch_github(client: httpx.Client, query: str) -> str | None:
    """Fetch and sanitize GitHub repository search results."""
    try:
        gh_resp = client.get(
            "https://api.github.com/search/repositories",
            params={"q": query, "sort": "stars", "per_page": 3},
            headers={"User-Agent": "CodeSphereAssistant/1.0"},
        )
        if gh_resp.status_code == 200:
            repos = gh_resp.json().get("items", [])
            if repos:
                gh_lines = ["GitHub Repositories:"]
                for repo in repos:
                    name = _sanitize_external_text(repo.get("full_name"), max_len=120, default="unknown")
                    url = _sanitize_external_url(repo.get("html_url"))
                    stars = repo.get("stargazers_count", 0)
                    desc = _sanitize_external_text(
                        repo.get("description"), max_len=240, default="No description"
                    )
                    label = f"[{name}]({url})" if url else name
                    gh_lines.append(f"- {label} ({stars} stars): {desc}")
                return "\n".join(gh_lines)
    except Exception as exc:
        logger.warning("GitHub search failed: %s", exc)
    return None


@tool
def search_external_resources(query: str) -> str:
    """Search external developer resources (StackOverflow and GitHub) for coding help.

    Use this tool for programming questions, library APIs, error messages,
    open-source projects, or technical topics outside the club's local docs.

    Args:
        query: Search query describing the programming topic or issue.

    Returns:
        Formatted summaries and links from StackOverflow and GitHub.
    """
    with httpx.Client(timeout=4.0) as client:
        with ThreadPoolExecutor(max_workers=2) as executor:
            so_future = executor.submit(_fetch_stackoverflow, client, query)
            gh_future = executor.submit(_fetch_github, client, query)
            so_section = so_future.result()
            gh_section = gh_future.result()

    sections = [s for s in (so_section, gh_section) if s]
    if not sections:
        return "No external resources were found for that query."
    return "\n\n".join(sections)


def get_web_search_tool() -> TavilySearchResults:
    """Create the Tavily web search tool for current external documentation."""
    return TavilySearchResults(
        max_results=3,
        name="tavily_web_search",
        description=(
            "Search the web for up-to-date programming documentation, library APIs, "
            "error messages, or general technical information not found in club docs."
        ),
    )


def get_tools() -> list[BaseTool]:
    """Return all tools available to the coding club assistant agent."""
    tools: list[BaseTool] = [search_club_knowledge, search_external_resources]
    tavily_key = os.getenv("TAVILY_API_KEY", "").strip()
    if tavily_key and not tavily_key.startswith("tvly-your-"):
        tools.append(get_web_search_tool())
    else:
        logger.info(
            "TAVILY_API_KEY is not configured; using built-in external resource search (StackOverflow + GitHub)."
        )
    return tools
