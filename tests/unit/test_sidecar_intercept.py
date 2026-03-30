"""Unit tests for nav.sidecar.intercept — proactive and reactive enforcement."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from nav.sidecar.intercept import (
    enforce_response_anthropic,
    enforce_response_openai,
    strip_blocked_tools_anthropic,
    strip_blocked_tools_openai,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_engine(allowed: list[str]) -> MagicMock:
    engine = MagicMock()
    engine.is_allowed.side_effect = lambda agent_id, name: name in allowed
    engine.get_policy_hash.return_value = "deadbeef"
    return engine


def make_logger() -> MagicMock:
    return MagicMock()


OPENAI_TOOLS = [
    {"type": "function", "function": {"name": "fetch_data", "description": "fetches"}},
    {"type": "function", "function": {"name": "delete_record", "description": "deletes"}},
]

ANTHROPIC_TOOLS = [
    {"name": "fetch_data", "description": "fetches", "input_schema": {}},
    {"name": "delete_record", "description": "deletes", "input_schema": {}},
]


# ---------------------------------------------------------------------------
# strip_blocked_tools_openai
# ---------------------------------------------------------------------------


class TestStripBlockedToolsOpenai:
    def test_allows_allowed_tools(self):
        engine = make_engine(["fetch_data"])
        body = {"tools": OPENAI_TOOLS[:1]}  # only fetch_data
        result = strip_blocked_tools_openai(body, "agent-a", engine, make_logger(), "run-1")
        assert len(result["tools"]) == 1
        assert result["tools"][0]["function"]["name"] == "fetch_data"

    def test_removes_blocked_tools(self):
        engine = make_engine(["fetch_data"])
        body = {"tools": list(OPENAI_TOOLS)}
        result = strip_blocked_tools_openai(body, "agent-a", engine, make_logger(), "run-1")
        names = [t["function"]["name"] for t in result["tools"]]
        assert "fetch_data" in names
        assert "delete_record" not in names

    def test_all_blocked_removes_tools_key(self):
        engine = make_engine([])
        body = {"tools": list(OPENAI_TOOLS), "tool_choice": "auto"}
        result = strip_blocked_tools_openai(body, "agent-a", engine, make_logger(), "run-1")
        assert "tools" not in result
        assert "tool_choice" not in result

    def test_no_tools_key_returns_unchanged(self):
        engine = make_engine([])
        body = {"messages": [{"role": "user", "content": "hello"}]}
        result = strip_blocked_tools_openai(body, "agent-a", engine, make_logger(), "run-1")
        assert result == body

    def test_logs_allowed_verdict(self):
        engine = make_engine(["fetch_data"])
        logger = make_logger()
        body = {"tools": OPENAI_TOOLS[:1]}
        strip_blocked_tools_openai(body, "agent-a", engine, logger, "run-1")
        call_kwargs = logger.log.call_args[1]
        assert call_kwargs["verdict"] == "ALLOWED"
        assert call_kwargs["tool"] == "fetch_data"

    def test_logs_blocked_verdict(self):
        engine = make_engine(["fetch_data"])
        logger = make_logger()
        body = {"tools": list(OPENAI_TOOLS)}
        strip_blocked_tools_openai(body, "agent-a", engine, logger, "run-1")
        calls = logger.log.call_args_list
        verdicts = {c[1]["tool"]: c[1]["verdict"] for c in calls}
        assert verdicts["fetch_data"] == "ALLOWED"
        assert verdicts["delete_record"] == "BLOCKED"

    def test_tool_without_name_is_blocked(self):
        engine = make_engine(["fetch_data"])
        logger = make_logger()
        bad_tool = {"type": "function", "function": {}}  # no name
        body = {"tools": [bad_tool]}
        result = strip_blocked_tools_openai(body, "agent-a", engine, logger, "run-1")
        assert "tools" not in result
        call_kwargs = logger.log.call_args[1]
        assert call_kwargs["verdict"] == "BLOCKED"
        assert call_kwargs["tool"] == "<unknown>"


# ---------------------------------------------------------------------------
# strip_blocked_tools_anthropic
# ---------------------------------------------------------------------------


class TestStripBlockedToolsAnthropic:
    def test_allows_allowed_tools(self):
        engine = make_engine(["fetch_data"])
        body = {"tools": ANTHROPIC_TOOLS[:1]}
        result = strip_blocked_tools_anthropic(body, "agent-a", engine, make_logger(), "run-1")
        assert len(result["tools"]) == 1
        assert result["tools"][0]["name"] == "fetch_data"

    def test_removes_blocked_tools(self):
        engine = make_engine(["fetch_data"])
        body = {"tools": list(ANTHROPIC_TOOLS)}
        result = strip_blocked_tools_anthropic(body, "agent-a", engine, make_logger(), "run-1")
        names = [t["name"] for t in result["tools"]]
        assert "fetch_data" in names
        assert "delete_record" not in names

    def test_all_blocked_removes_tools_key(self):
        engine = make_engine([])
        body = {"tools": list(ANTHROPIC_TOOLS), "tool_choice": {"type": "auto"}}
        result = strip_blocked_tools_anthropic(body, "agent-a", engine, make_logger(), "run-1")
        assert "tools" not in result
        assert "tool_choice" not in result

    def test_no_tools_key_returns_unchanged(self):
        engine = make_engine([])
        body = {"messages": [{"role": "user", "content": "hello"}]}
        result = strip_blocked_tools_anthropic(body, "agent-a", engine, make_logger(), "run-1")
        assert result == body


# ---------------------------------------------------------------------------
# enforce_response_openai
# ---------------------------------------------------------------------------


class TestEnforceResponseOpenai:
    def _make_response(self, tool_names: list[str]) -> dict:
        tool_calls = [
            {"id": f"call_{i}", "type": "function", "function": {"name": n, "arguments": "{}"}}
            for i, n in enumerate(tool_names)
        ]
        return {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": tool_calls,
                    },
                    "finish_reason": "tool_calls",
                }
            ]
        }

    def test_allowed_tool_passes_through(self):
        engine = make_engine(["fetch_data"])
        resp = self._make_response(["fetch_data"])
        result = enforce_response_openai(resp, "agent-a", engine, make_logger(), "run-1")
        # Should be the same object — not modified
        assert result is resp

    def test_blocked_tool_clears_tool_calls(self):
        engine = make_engine(["fetch_data"])
        resp = self._make_response(["delete_record"])
        result = enforce_response_openai(resp, "agent-a", engine, make_logger(), "run-1")
        message = result["choices"][0]["message"]
        assert message["tool_calls"] is None
        assert "delete_record" in message["content"]
        assert "blocked" in message["content"].lower()

    def test_blocked_tool_logs_verdict(self):
        engine = make_engine([])
        logger = make_logger()
        resp = self._make_response(["delete_record"])
        enforce_response_openai(resp, "agent-a", engine, logger, "run-1")
        call_kwargs = logger.log.call_args[1]
        assert call_kwargs["verdict"] == "BLOCKED"
        assert call_kwargs["tool"] == "delete_record"

    def test_no_tool_calls_returns_unchanged(self):
        engine = make_engine([])
        resp = {
            "choices": [
                {"message": {"role": "assistant", "content": "Hello!", "tool_calls": None}}
            ]
        }
        result = enforce_response_openai(resp, "agent-a", engine, make_logger(), "run-1")
        assert result is resp

    def test_empty_choices_returns_unchanged(self):
        engine = make_engine([])
        resp = {"choices": []}
        result = enforce_response_openai(resp, "agent-a", engine, make_logger(), "run-1")
        assert result is resp


# ---------------------------------------------------------------------------
# enforce_response_anthropic
# ---------------------------------------------------------------------------


class TestEnforceResponseAnthropic:
    def _make_response(self, tool_names: list[str]) -> dict:
        content = [
            {"type": "tool_use", "id": f"toolu_{i}", "name": n, "input": {}}
            for i, n in enumerate(tool_names)
        ]
        return {
            "content": content,
            "stop_reason": "tool_use",
            "role": "assistant",
        }

    def test_allowed_tool_passes_through(self):
        engine = make_engine(["fetch_data"])
        resp = self._make_response(["fetch_data"])
        result = enforce_response_anthropic(resp, "agent-a", engine, make_logger(), "run-1")
        assert result is resp

    def test_blocked_tool_replaced_with_text(self):
        engine = make_engine(["fetch_data"])
        resp = self._make_response(["delete_record"])
        result = enforce_response_anthropic(resp, "agent-a", engine, make_logger(), "run-1")
        assert result["content"][0]["type"] == "text"
        assert "delete_record" in result["content"][0]["text"]
        assert result["stop_reason"] == "end_turn"

    def test_mixed_tools_only_blocks_blocked(self):
        engine = make_engine(["fetch_data"])
        resp = self._make_response(["fetch_data", "delete_record"])
        result = enforce_response_anthropic(resp, "agent-a", engine, make_logger(), "run-1")
        types = [b["type"] for b in result["content"]]
        assert types == ["tool_use", "text"]  # fetch_data kept, delete_record replaced

    def test_blocked_tool_logs_verdict(self):
        engine = make_engine([])
        logger = make_logger()
        resp = self._make_response(["delete_record"])
        enforce_response_anthropic(resp, "agent-a", engine, logger, "run-1")
        call_kwargs = logger.log.call_args[1]
        assert call_kwargs["verdict"] == "BLOCKED"
        assert call_kwargs["tool"] == "delete_record"

    def test_empty_content_returns_unchanged(self):
        engine = make_engine([])
        resp = {"content": [], "stop_reason": "end_turn"}
        result = enforce_response_anthropic(resp, "agent-a", engine, make_logger(), "run-1")
        assert result is resp
