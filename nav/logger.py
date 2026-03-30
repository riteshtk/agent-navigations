"""
Agent Navigations — Audit logger.

Writes structured JSON audit entries to per-agent log files.
The audit log is a compliance artifact — if we cannot write it,
we raise LogFailureError to block the tool call.

Per-agent files prevent concurrent write corruption:
    audit-{agent_id}.jsonl

Retry policy: 3 attempts with exponential backoff (0.1s, 0.2s, 0.4s).
If all attempts fail, raises LogFailureError.

Log entry schema:
    {
        "run_id":       "<uuid>",         # stable per agent invocation
        "agent_id":     "<id>",
        "tool":         "<name>",
        "verdict":      "ALLOWED" | "BLOCKED",
        "policy_hash":  "<sha256>",       # self-attesting compliance artifact
        "timestamp":    "<ISO 8601>"
    }
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from .exceptions import LogFailureError

_RETRY_DELAYS = (0.1, 0.2, 0.4)  # seconds


class AuditLogger:
    """
    Append-only audit logger for one agent.

    Args:
        agent_id:  The agent this logger belongs to.
        log_dir:   Directory for audit files. None → stdout (dev mode).
    """

    def __init__(self, agent_id: str, log_dir: str | Path | None = None) -> None:
        if not agent_id or not isinstance(agent_id, str):
            raise ValueError("agent_id must be a non-empty string")
        # Reject path-traversal characters to prevent audit log path injection.
        # agent_id is used as part of the log filename; it must be a simple identifier.
        import re
        if not re.match(r"^[a-zA-Z0-9_\-]+$", agent_id):
            raise ValueError(
                f"agent_id '{agent_id}' contains invalid characters. "
                f"Use only letters, digits, hyphens, and underscores."
            )
        self.agent_id = agent_id
        self._log_dir = Path(log_dir) if log_dir else None
        if self._log_dir:
            self._log_dir.mkdir(parents=True, exist_ok=True)

    @property
    def log_dir(self) -> "Path | None":
        """Public read-only accessor for the log directory."""
        return self._log_dir

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def log(
        self,
        *,
        run_id: str,
        tool: str,
        verdict: Literal["ALLOWED", "BLOCKED"],
        policy_hash: str,
    ) -> None:
        """
        Write one audit entry.

        Raises LogFailureError if the entry cannot be written after retries.
        """
        entry = {
            "run_id": run_id,
            "agent_id": self.agent_id,
            "tool": tool,
            "verdict": verdict,
            "policy_hash": policy_hash,
            "timestamp": _now_iso(),
        }
        line = json.dumps(entry, separators=(",", ":")) + "\n"

        if self._log_dir is None:
            self._write_stdout(line)
        else:
            self._write_file(line)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _write_stdout(self, line: str) -> None:
        try:
            sys.stdout.write(line)
            sys.stdout.flush()
        except OSError as e:
            raise LogFailureError(f"stdout write failed: {e}") from e

    def _write_file(self, line: str) -> None:
        path = self._log_dir / f"audit-{self.agent_id}.jsonl"
        last_exc: Exception | None = None

        for delay in (*_RETRY_DELAYS, None):
            try:
                with path.open("a", encoding="utf-8") as f:
                    f.write(line)
                return  # success
            except OSError as e:
                last_exc = e
                if delay is not None:
                    time.sleep(delay)

        raise LogFailureError(
            f"Cannot write to {path} after {len(_RETRY_DELAYS) + 1} attempts: {last_exc}"
        ) from last_exc


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
