"""FastAPI server for the Coding Club Agentic RAG Assistant.

Exposes:
- ``GET /``: Serves the demo page with the floatable bot widget.
- ``GET /health``: Health check endpoint.
- ``GET /models``: Lists available LLM providers and allowed models.
- ``POST /session``: Issues a server-signed ``session_id`` token.
- ``POST /chat/stream``: Streams agent responses over Server-Sent Events
  (``text/event-stream``) using LangGraph's ``astream_events(..., version="v2")``.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import re
import secrets
import time
from collections import defaultdict, deque
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlparse

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from langchain_core.messages import HumanMessage
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel, Field

from agent import (
    ALLOWED_MODELS,
    PROVIDER_CONFIGS,
    Provider,
    build_agent,
    create_checkpointer,
    get_default_provider,
    is_provider_configured,
)

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

_FALLBACK_SESSION_SECRET = secrets.token_hex(32)
_warned_fallback_secret = False
SESSION_TTL_SECONDS = 86400  # 24 hours

_ABUSIVE_WORDS_PATTERN = re.compile(
    r"\b("
    r"fuck(?:ing|ed|er|s)?|shit(?:ty|s)?|bitch(?:es)?|asshole(?:s)?|"
    r"bastard(?:s)?|dick(?:head|s)?|cunt(?:s)?|slut(?:s)?|whore(?:s)?|"
    r"motherfucker(?:s)?|bullshit|dumbass|jackass|moron(?:s)?|idiot(?:s)?|"
    r"retard(?:ed|s)?|stfu|gtfo|kys"
    r")\b",
    re.IGNORECASE,
)


def contains_abusive_language(text: str) -> bool:
    """Return True if ``text`` contains abusive or offensive language."""
    return bool(_ABUSIVE_WORDS_PATTERN.search(text))


def _persist_session_secret_to_env(secret: str, env_path: Path | None = None) -> bool:
    """Persist a generated SESSION_SECRET to ``.env`` if the file is writable."""
    target = env_path or (Path(__file__).resolve().parent / ".env")
    if not target.exists():
        return False
    try:
        lines = target.read_text(encoding="utf-8").splitlines()
        updated = False
        new_lines: list[str] = []
        for line in lines:
            if line.strip().startswith("SESSION_SECRET="):
                new_lines.append(f"SESSION_SECRET={secret}")
                updated = True
            else:
                new_lines.append(line)
        if not updated:
            new_lines.append(f"SESSION_SECRET={secret}")
        target.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
        return True
    except OSError:
        return False


def _get_session_secret() -> bytes:
    """Return the HMAC secret from env, auto-generating and saving to .env if missing."""
    global _warned_fallback_secret
    configured = os.getenv("SESSION_SECRET", "").strip()
    if configured and configured != "change-me-to-a-long-random-secret":
        return configured.encode("utf-8")

    generated = secrets.token_hex(32)
    os.environ["SESSION_SECRET"] = generated
    if _persist_session_secret_to_env(generated):
        logger.info("Generated a new SESSION_SECRET and saved it to .env.")
    elif not _warned_fallback_secret:
        logger.warning(
            "SESSION_SECRET is not set or uses the default placeholder; "
            "generated an ephemeral in-memory secret."
        )
        _warned_fallback_secret = True
    return generated.encode("utf-8")


def create_signed_session_id() -> str:
    """Generate a random token with an issued-at timestamp and HMAC-SHA256 signature."""
    raw_id = secrets.token_urlsafe(16)
    issued_at = str(int(time.time()))
    payload = f"{raw_id}.{issued_at}"
    sig = hmac.new(_get_session_secret(), payload.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{payload}.{sig}"


def verify_signed_session_id(session_id: str, max_age: int = SESSION_TTL_SECONDS) -> bool:
    """Verify that ``session_id`` was issued by this server and has not expired."""
    parts = session_id.split(".")
    if len(parts) != 3:
        return False
    raw_id, issued_at_str, provided_sig = parts
    if not raw_id or not issued_at_str or not provided_sig:
        return False
    try:
        issued_at = int(issued_at_str)
    except ValueError:
        return False
    now = int(time.time())
    if now - issued_at > max_age or issued_at > now + 60:
        return False
    payload = f"{raw_id}.{issued_at_str}"
    expected_sig = hmac.new(
        _get_session_secret(), payload.encode("utf-8"), hashlib.sha256
    ).hexdigest()
    return hmac.compare_digest(provided_sig, expected_sig)


def _get_cors_origins() -> list[str]:
    """Parse and validate allowed CORS origins from ``CORS_ORIGINS`` env var."""
    raw = os.getenv(
        "CORS_ORIGINS", "http://127.0.0.1:8000,http://localhost:8000"
    ).strip()
    origins: list[str] = []
    for entry in raw.split(","):
        origin = entry.strip()
        if not origin:
            continue
        if origin == "*":
            logger.warning("Ignoring wildcard '*' in CORS_ORIGINS.")
            continue
        parsed = urlparse(origin)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            logger.warning(
                "Ignoring invalid CORS origin '%s' (must use http or https scheme).",
                origin,
            )
            continue
        origins.append(origin)
    return origins or ["http://127.0.0.1:8000"]


def _get_rate_limit() -> int:
    """Return max requests per minute per IP from ``RATE_LIMIT_PER_MINUTE``."""
    try:
        limit = int(os.getenv("RATE_LIMIT_PER_MINUTE", "20"))
        return max(1, limit)
    except ValueError:
        return 20


class RateLimiter:
    """In-memory sliding-window rate limiter keyed by client IP with bounded size."""

    def __init__(self, window_seconds: int = 60, max_clients: int = 5000) -> None:
        self._window = window_seconds
        self._max_clients = max_clients
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def check(self, client_ip: str, limit: int) -> None:
        """Raise HTTP 429 if ``client_ip`` exceeds ``limit`` requests in window."""
        now = time.monotonic()
        if len(self._hits) >= self._max_clients and client_ip not in self._hits:
            stale = [
                ip for ip, q in self._hits.items()
                if not q or now - q[-1] > self._window
            ]
            for ip in stale:
                del self._hits[ip]
            if len(self._hits) >= self._max_clients:
                raise HTTPException(
                    status_code=429,
                    detail="Rate limit exceeded. Too many active clients, please wait a moment.",
                )

        bucket = self._hits[client_ip]
        while bucket and now - bucket[0] > self._window:
            bucket.popleft()
        if len(bucket) >= limit:
            raise HTTPException(
                status_code=429,
                detail="Rate limit exceeded. Please wait a moment before sending more messages.",
            )
        bucket.append(now)


class ChatRequest(BaseModel):
    """Request payload for the streaming chat endpoint."""

    message: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="User message to send to the assistant (max 2000 characters).",
    )
    session_id: str = Field(
        ...,
        min_length=1,
        max_length=128,
        description="Server-issued signed session identifier from POST /session.",
    )
    provider: Provider | None = Field(
        default=None,
        description=(
            "LLM provider to use ('nvidia', 'gemini', 'kimi', 'qwen', 'deepseek', or 'ollama'). "
            "Defaults to DEFAULT_PROVIDER."
        ),
    )
    model: str | None = Field(
        default=None,
        max_length=100,
        description="Optional allowlisted model ID override.",
    )


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Initialize shared checkpointer, agent cache, and rate limiter on startup."""
    app.state.checkpointer = create_checkpointer()
    app.state.agents = {}
    app.state.rate_limiter = RateLimiter()
    default_provider = get_default_provider()
    try:
        _get_or_build_agent(app, default_provider, None)
    except Exception as exc:
        logger.warning(
            "Skipped pre-warming default agent (%s): %s",
            default_provider,
            exc,
        )
    logger.info(
        "Coding Club Agentic RAG server ready (default provider: %s).",
        default_provider,
    )
    yield


app = FastAPI(
    title="CodeSphere Assistant",
    description=(
        "FastAPI + LangGraph streaming assistant supporting NVIDIA NIM (Nemotron & Kimi), "
        "Google Gemini, Qwen, DeepSeek, and Ollama (Local)."
    ),
    version="1.2.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_get_cors_origins(),
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

STATIC_DIR = Path(__file__).resolve().parent / "static"
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _get_or_build_agent(
    app_instance: FastAPI,
    provider: Provider,
    model: str | None,
) -> CompiledStateGraph:
    """Return a cached compiled agent for ``(provider, model)`` sharing memory."""
    cache_key = (provider, model)
    agents: dict[tuple[Provider, str | None], CompiledStateGraph] = app_instance.state.agents
    if cache_key not in agents:
        agents[cache_key] = build_agent(
            checkpointer=app_instance.state.checkpointer,
            provider=provider,
            model=model,
        )
        logger.info("Compiled agent graph for provider='%s', model='%s'.", provider, model or "default")
    return agents[cache_key]


def _extract_text(content: object) -> str:
    """Extract plain text from a LangChain message chunk content field."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
            elif isinstance(item, str):
                parts.append(item)
        return "".join(parts)
    return ""


async def _event_stream(
    agent: CompiledStateGraph,
    message: str,
    session_id: str,
) -> AsyncIterator[str]:
    """Stream LLM tokens as Server-Sent Events and terminate with [DONE]."""
    config = {"configurable": {"thread_id": session_id}}
    inputs = {"messages": [HumanMessage(content=message)]}
    in_think = False
    pending = ""
    emitted_any = False

    def _clean_chunk(text: str) -> str:
        nonlocal in_think, pending
        buf = pending + text
        pending = ""
        out: list[str] = []
        while buf:
            if in_think:
                end_idx = buf.find("</think>")
                if end_idx == -1:
                    if len(buf) > 8:
                        pending = buf[-8:]
                    return "".join(out)
                buf = buf[end_idx + 8 :]
                in_think = False
            else:
                start_idx = buf.find("<think>")
                if start_idx == -1:
                    # Hold back potential partial "<think>" suffix at end of chunk
                    lt_idx = buf.rfind("<")
                    if lt_idx != -1 and "<think>".startswith(buf[lt_idx:]):
                        out.append(buf[:lt_idx])
                        pending = buf[lt_idx:]
                    else:
                        out.append(buf)
                    break
                out.append(buf[:start_idx])
                buf = buf[start_idx + 7 :]
                in_think = True
        return "".join(out)

    try:
        async for event in agent.astream_events(inputs, config=config, version="v2"):
            if event.get("event") != "on_chat_model_stream":
                continue

            chunk = event.get("data", {}).get("chunk")
            if chunk is None:
                continue

            raw_token = _extract_text(getattr(chunk, "content", ""))
            if not raw_token:
                continue

            token = _clean_chunk(raw_token)
            if not emitted_any:
                token = token.lstrip("\r\n")
            if token:
                emitted_any = True
                payload = json.dumps({"token": token}, separators=(",", ":"))
                yield f"data: {payload}\n\n"

        if pending and not in_think:
            tail = pending if emitted_any else pending.lstrip("\r\n")
            if tail:
                payload = json.dumps({"token": tail}, separators=(",", ":"))
                yield f"data: {payload}\n\n"
    except Exception as exc:
        logger.exception("Error during agent streaming for session.")
        err_str = str(exc)
        if "503" in err_str or "Overloaded" in err_str or "429" in err_str:
            client_msg = (
                "The selected model is currently busy/overloaded on the provider's server. "
                "Please try again in a moment or switch to another model."
            )
        else:
            client_msg = "An internal error occurred while generating a response."
        error_payload = json.dumps({"error": client_msg}, separators=(",", ":"))
        yield f"data: {error_payload}\n\n"
    finally:
        yield "data: [DONE]\n\n"


@app.get("/", include_in_schema=False)
async def serve_demo_page() -> FileResponse:
    """Serve the demo page showcasing the floatable coding club bot widget."""
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Demo page not found.")
    return FileResponse(
        str(index_path),
        headers={
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "X-Content-Type-Options": "nosniff",
            "X-Frame-Options": "SAMEORIGIN",
        },
    )


@app.get("/health")
async def health_check() -> dict[str, str]:
    """Return service health status."""
    return {"status": "ok"}


@app.post("/session")
async def create_session(raw_request: Request) -> dict[str, str]:
    """Issue a new server-signed session_id for chat continuity."""
    client_ip = raw_request.client.host if raw_request.client else "unknown"
    app.state.rate_limiter.check(f"session:{client_ip}", _get_rate_limit() * 2)
    return {"session_id": create_signed_session_id()}


@app.get("/models")
async def list_models() -> dict[str, object]:
    """List available LLM providers and their configuration status."""
    providers = [
        {
            "provider": name,
            "label": cfg["label"],
            "default_model": cfg["default_model"],
            "allowed_models": sorted(ALLOWED_MODELS[name]),
            "configured": is_provider_configured(name),
        }
        for name, cfg in PROVIDER_CONFIGS.items()
    ]
    return {
        "default_provider": get_default_provider(),
        "providers": providers,
    }


@app.post("/chat/stream")
async def chat_stream(request: ChatRequest, raw_request: Request) -> StreamingResponse:
    """Stream assistant tokens over Server-Sent Events (SSE)."""
    client_ip = raw_request.client.host if raw_request.client else "unknown"
    app.state.rate_limiter.check(client_ip, _get_rate_limit())

    if not verify_signed_session_id(request.session_id):
        raise HTTPException(
            status_code=403,
            detail="Invalid or expired session_id. Request a new one from POST /session.",
        )

    provider: Provider = request.provider or get_default_provider()
    if not is_provider_configured(provider):
        raise HTTPException(
            status_code=500,
            detail=f"Provider '{provider}' is not configured on the server.",
        )

    if request.model is not None and request.model not in ALLOWED_MODELS[provider]:
        raise HTTPException(
            status_code=422,
            detail=f"Model '{request.model}' is not allowed for provider '{provider}'.",
        )

    message = request.message.strip()
    if not message:
        raise HTTPException(status_code=422, detail="Message cannot be empty.")

    if contains_abusive_language(message):
        async def _warning_stream() -> AsyncIterator[str]:
            payload = json.dumps({
                "warning": True,
                "token": "⚠️ Please keep the chat respectful. Abusive or offensive language is not allowed in CodeSphere Assistant.",
            })
            yield f"data: {payload}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(
            _warning_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    agent = _get_or_build_agent(app, provider=provider, model=request.model)
    return StreamingResponse(
        _event_stream(agent=agent, message=message, session_id=request.session_id),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
