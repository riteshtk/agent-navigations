"""FastAPI application — OpenAI and Anthropic proxy routes.

Customer setup (ONE line change, no code changes):

    # OpenAI SDK / LangChain / AutoGen / any OpenAI-compatible framework:
    export OPENAI_BASE_URL=http://nav-sidecar:8080/openai/v1
    export X_NAV_AGENT_ID=loan-processor          # or set X-Nav-Agent-Id header

    # Anthropic SDK / any Anthropic-compatible framework:
    export ANTHROPIC_BASE_URL=http://nav-sidecar:8080/anthropic
    export X_NAV_AGENT_ID=loan-processor

The proxy:
  1. Strips blocked tools from the request before forwarding (proactive)
  2. Optionally scans the response for rogue tool_calls (reactive)
  3. Forwards all requests transparently — auth, headers, everything

Routes:
    POST /openai/v1/chat/completions   — OpenAI chat completions proxy
    POST /anthropic/v1/messages        — Anthropic messages proxy
    GET  /healthz                      — liveness probe
    GET  /readyz                       — readiness probe (policy loaded check)
"""

from __future__ import annotations

import json
import uuid
from contextlib import asynccontextmanager
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse

from nav.exceptions import PolicyLoadError
from nav.logger import AuditLogger
from nav.policy import YamlPolicyEngine
from nav.sidecar.config import SidecarConfig
from nav.sidecar.intercept import (
    enforce_response_anthropic,
    enforce_response_openai,
    strip_blocked_tools_anthropic,
    strip_blocked_tools_openai,
)

# Headers that must not be forwarded upstream (hop-by-hop + host)
_HOP_BY_HOP = frozenset(
    [
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailers",
        "transfer-encoding",
        "upgrade",
        "host",
        "content-length",  # httpx recalculates this
    ]
)


def create_app(config: SidecarConfig | None = None) -> FastAPI:
    """Create and configure the FastAPI sidecar application.

    Args:
        config: Optional SidecarConfig. If None, config is read from environment.
    """
    cfg = config or SidecarConfig()
    engine = YamlPolicyEngine()
    engine.load(cfg.policy_dir)

    log_dir = cfg.log_dir or None
    # AuditLogger is per-agent; we create lazily and cache.
    _loggers: dict[str, AuditLogger] = {}

    def _get_logger(agent_id: str) -> AuditLogger:
        if agent_id not in _loggers:
            _loggers[agent_id] = AuditLogger(agent_id=agent_id, log_dir=log_dir)
        return _loggers[agent_id]

    http_client = httpx.AsyncClient(timeout=120.0, follow_redirects=True)

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        yield
        await http_client.aclose()

    app = FastAPI(
        title="nav-sidecar",
        description="Framework-agnostic AI agent policy enforcement proxy",
        version="0.1.0",
        lifespan=lifespan,
    )

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    def _forward_headers(request: Request) -> dict[str, str]:
        """Build upstream headers from the incoming request, dropping hop-by-hop."""
        return {
            k: v
            for k, v in request.headers.items()
            if k.lower() not in _HOP_BY_HOP
        }

    def _resolve_agent(request: Request) -> str:
        raw = request.headers.get("x-nav-agent-id")
        agent_id = cfg.resolve_agent_id(raw)
        if not agent_id:
            raise HTTPException(
                status_code=400,
                detail=(
                    "Missing agent identity. Set the X-Nav-Agent-Id request header "
                    "or the NAV_AGENT_ID environment variable."
                ),
            )
        try:
            engine.is_allowed(agent_id, "__probe__")  # verifies policy is loaded
        except PolicyLoadError:
            raise HTTPException(
                status_code=404,
                detail=f"No policy found for agent '{agent_id}'. "
                       f"Ensure a policy YAML exists in {cfg.policy_dir}.",
            )
        return agent_id

    # ------------------------------------------------------------------
    # OpenAI proxy — POST /openai/v1/chat/completions
    # ------------------------------------------------------------------

    @app.post("/openai/v1/chat/completions")
    async def openai_chat_completions(request: Request) -> Response:
        agent_id = _resolve_agent(request)
        run_id = str(uuid.uuid4())
        logger = _get_logger(agent_id)

        body = await request.json()
        is_streaming = body.get("stream", False)

        # --- Proactive: strip blocked tools ---
        body = strip_blocked_tools_openai(body, agent_id, engine, logger, run_id)

        upstream_url = cfg.upstream_openai.rstrip("/") + "/v1/chat/completions"
        headers = _forward_headers(request)

        if is_streaming:
            # Pass streaming responses through transparently.
            # Proactive enforcement already applied above.
            return await _stream_upstream(upstream_url, headers, body)

        # --- Non-streaming: forward and reactive-enforce response ---
        resp = await http_client.post(upstream_url, headers=headers, json=body)
        response_body = resp.json()

        if cfg.enforce_reactive and resp.status_code == 200:
            response_body = enforce_response_openai(
                response_body, agent_id, engine, logger, run_id
            )

        return JSONResponse(content=response_body, status_code=resp.status_code)

    # ------------------------------------------------------------------
    # Anthropic proxy — POST /anthropic/v1/messages
    # ------------------------------------------------------------------

    @app.post("/anthropic/v1/messages")
    async def anthropic_messages(request: Request) -> Response:
        agent_id = _resolve_agent(request)
        run_id = str(uuid.uuid4())
        logger = _get_logger(agent_id)

        body = await request.json()
        is_streaming = body.get("stream", False)

        # --- Proactive: strip blocked tools ---
        body = strip_blocked_tools_anthropic(body, agent_id, engine, logger, run_id)

        upstream_url = cfg.upstream_anthropic.rstrip("/") + "/v1/messages"
        headers = _forward_headers(request)

        if is_streaming:
            return await _stream_upstream(upstream_url, headers, body)

        resp = await http_client.post(upstream_url, headers=headers, json=body)
        response_body = resp.json()

        if cfg.enforce_reactive and resp.status_code == 200:
            response_body = enforce_response_anthropic(
                response_body, agent_id, engine, logger, run_id
            )

        return JSONResponse(content=response_body, status_code=resp.status_code)

    # ------------------------------------------------------------------
    # Health endpoints
    # ------------------------------------------------------------------

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz")
    async def readyz() -> dict[str, Any]:
        ids = engine.agent_ids()
        return {"status": "ok", "agents_loaded": list(ids)}

    # ------------------------------------------------------------------
    # Streaming helper
    # ------------------------------------------------------------------

    async def _stream_upstream(url: str, headers: dict, body: dict) -> StreamingResponse:
        """Forward a streaming (SSE) response transparently."""
        async def _generate():
            async with http_client.stream("POST", url, headers=headers, json=body) as r:
                async for chunk in r.aiter_bytes():
                    yield chunk

        return StreamingResponse(
            _generate(),
            media_type="text/event-stream",
            headers={"cache-control": "no-cache"},
        )

    return app
