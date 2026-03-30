"""Sidecar configuration — loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class SidecarConfig:
    """All sidecar knobs, settable via environment variables.

    Environment variables (all optional, with defaults):
        NAV_POLICY_DIR      — path to YAML policy directory (default: ./policies)
        NAV_AGENT_ID        — fallback agent_id when header is missing (default: "")
        NAV_LOG_DIR         — audit log directory; empty = stdout (default: "")
        NAV_UPSTREAM_OPENAI — upstream OpenAI base URL (default: https://api.openai.com)
        NAV_UPSTREAM_ANTHROPIC — upstream Anthropic base URL (default: https://api.anthropic.com)
        NAV_PORT            — port to listen on (default: 8080)
        NAV_HOST            — host to bind (default: 0.0.0.0)
        NAV_ENFORCE_REACTIVE — block tool_calls even if they slipped through (default: true)
    """

    policy_dir: Path = field(default_factory=lambda: Path(os.getenv("NAV_POLICY_DIR", "policies")))
    agent_id: str = field(default_factory=lambda: os.getenv("NAV_AGENT_ID", ""))
    log_dir: str = field(default_factory=lambda: os.getenv("NAV_LOG_DIR", ""))
    upstream_openai: str = field(
        default_factory=lambda: os.getenv("NAV_UPSTREAM_OPENAI", "https://api.openai.com")
    )
    upstream_anthropic: str = field(
        default_factory=lambda: os.getenv("NAV_UPSTREAM_ANTHROPIC", "https://api.anthropic.com")
    )
    port: int = field(default_factory=lambda: int(os.getenv("NAV_PORT", "8080")))
    host: str = field(default_factory=lambda: os.getenv("NAV_HOST", "0.0.0.0"))
    enforce_reactive: bool = field(
        default_factory=lambda: os.getenv("NAV_ENFORCE_REACTIVE", "true").lower() == "true"
    )

    def resolve_agent_id(self, header_value: str | None) -> str | None:
        """Return the agent_id to use for a request.

        Priority:
          1. X-Nav-Agent-Id request header
          2. NAV_AGENT_ID environment variable
          3. None (caller must reject the request)
        """
        return header_value or self.agent_id or None
