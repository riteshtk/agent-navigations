"""Unit tests for nav.registry — wrap_tools and NavigationRegistry."""

import uuid
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from nav.exceptions import PolicyViolationError
from nav.policy import YamlPolicyEngine
from nav.registry import NavigationRegistry, make_run_id, wrap_tools


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_tool(name: str) -> MagicMock:
    tool = MagicMock()
    tool.name = name
    return tool


def make_engine(tmp_path: Path, agent_id: str, allowed: list[str]) -> YamlPolicyEngine:
    content = f"agent_id: {agent_id}\nallowed_tools:\n"
    for t in allowed:
        content += f"  - {t}\n"
    (tmp_path / f"{agent_id}.yaml").write_text(content)
    engine = YamlPolicyEngine()
    engine.load(tmp_path)
    return engine


# ---------------------------------------------------------------------------
# make_run_id
# ---------------------------------------------------------------------------


class TestMakeRunId:
    def test_returns_valid_uuid(self):
        run_id = make_run_id()
        # Validate it's a proper UUID string
        parsed = uuid.UUID(run_id)
        assert str(parsed) == run_id

    def test_unique_each_call(self):
        assert make_run_id() != make_run_id()


# ---------------------------------------------------------------------------
# wrap_tools
# ---------------------------------------------------------------------------


class TestWrapTools:
    def test_returns_allowed_tools(self, tmp_path):
        engine = make_engine(tmp_path, "agent-a", ["fetch_data", "send_email"])
        t1 = make_tool("fetch_data")
        t2 = make_tool("send_email")
        t3 = make_tool("delete_record")
        result = wrap_tools([t1, t2, t3], agent_id="agent-a", engine=engine)
        assert t1 in result
        assert t2 in result
        assert t3 not in result

    def test_blocked_tool_silently_removed(self, tmp_path):
        engine = make_engine(tmp_path, "agent-a", ["fetch_data"])
        blocked = make_tool("delete_record")
        result = wrap_tools([blocked], agent_id="agent-a", engine=engine)
        assert result == []

    def test_preserves_order(self, tmp_path):
        engine = make_engine(tmp_path, "agent-a", ["t1", "t2", "t3"])
        tools = [make_tool("t3"), make_tool("t1"), make_tool("t2")]
        result = wrap_tools(tools, agent_id="agent-a", engine=engine)
        assert [t.name for t in result] == ["t3", "t1", "t2"]

    def test_empty_input_returns_empty(self, tmp_path):
        engine = make_engine(tmp_path, "agent-a", ["fetch_data"])
        assert wrap_tools([], agent_id="agent-a", engine=engine) == []

    def test_all_tools_blocked_returns_empty(self, tmp_path):
        engine = make_engine(tmp_path, "agent-a", ["allowed_tool"])
        tools = [make_tool("blocked1"), make_tool("blocked2")]
        result = wrap_tools(tools, agent_id="agent-a", engine=engine)
        assert result == []


# ---------------------------------------------------------------------------
# NavigationRegistry
# ---------------------------------------------------------------------------


class TestNavigationRegistry:
    def test_getitem_returns_allowed_tool(self, tmp_path):
        engine = make_engine(tmp_path, "agent-a", ["fetch_data"])
        logger = MagicMock()
        registry = NavigationRegistry("agent-a", engine, logger)
        tool = make_tool("fetch_data")
        registry.register([tool])
        assert registry["fetch_data"] is tool

    def test_getitem_raises_for_blocked_tool(self, tmp_path):
        engine = make_engine(tmp_path, "agent-a", ["fetch_data"])
        logger = MagicMock()
        registry = NavigationRegistry("agent-a", engine, logger)
        tool = make_tool("delete_record")
        registry.register([tool])
        with pytest.raises(PolicyViolationError) as exc_info:
            registry["delete_record"]
        assert exc_info.value.tool_name == "delete_record"
        assert exc_info.value.agent_id == "agent-a"

    def test_blocked_lookup_logs_to_audit(self, tmp_path):
        engine = make_engine(tmp_path, "agent-a", ["fetch_data"])
        logger = MagicMock()
        registry = NavigationRegistry("agent-a", engine, logger)
        registry.register([make_tool("delete_record")])
        with pytest.raises(PolicyViolationError):
            registry["delete_record"]
        logger.log.assert_called_once()
        call_kwargs = logger.log.call_args[1]
        assert call_kwargs["tool"] == "delete_record"
        assert call_kwargs["verdict"] == "BLOCKED"

    def test_getitem_raises_key_error_for_unregistered_tool(self, tmp_path):
        engine = make_engine(tmp_path, "agent-a", ["fetch_data"])
        logger = MagicMock()
        registry = NavigationRegistry("agent-a", engine, logger)
        # fetch_data is allowed but not registered
        with pytest.raises(KeyError, match="not found in registry"):
            registry["fetch_data"]

    def test_auto_generates_run_id_if_not_provided(self, tmp_path):
        engine = make_engine(tmp_path, "agent-a", ["fetch_data"])
        logger = MagicMock()
        registry = NavigationRegistry("agent-a", engine, logger)
        assert isinstance(registry._run_id, str)
        assert len(registry._run_id) == 36  # UUID format

    def test_uses_provided_run_id(self, tmp_path):
        engine = make_engine(tmp_path, "agent-a", ["fetch_data"])
        logger = MagicMock()
        registry = NavigationRegistry("agent-a", engine, logger, run_id="fixed-run-id")
        assert registry._run_id == "fixed-run-id"

    def test_register_multiple_tools(self, tmp_path):
        engine = make_engine(tmp_path, "agent-a", ["t1", "t2"])
        logger = MagicMock()
        registry = NavigationRegistry("agent-a", engine, logger)
        t1, t2 = make_tool("t1"), make_tool("t2")
        registry.register([t1, t2])
        assert registry["t1"] is t1
        assert registry["t2"] is t2
