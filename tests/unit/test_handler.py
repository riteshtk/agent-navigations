"""Unit tests for nav.handler — NavigationCallbackHandler and NavigationTool."""

from pathlib import Path
from typing import Optional
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from langchain_core.tools import BaseTool

from nav.exceptions import PolicyViolationError
from nav.handler import NavigationCallbackHandler, NavigationTool
from nav.policy import YamlPolicyEngine


# ---------------------------------------------------------------------------
# Concrete BaseTool subclass for NavigationTool tests
# ---------------------------------------------------------------------------


class _FakeTool(BaseTool):
    """Minimal BaseTool subclass for testing NavigationTool."""

    name: str
    description: str
    _return_value: str = "result"

    def _run(self, *args, **kwargs) -> str:
        return self._return_value

    async def _arun(self, *args, **kwargs) -> str:
        return self._return_value


def make_fake_tool(name: str, description: str = "a test tool", return_value: str = "result") -> _FakeTool:
    t = _FakeTool(name=name, description=description)
    t._return_value = return_value
    return t


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_engine(tmp_path: Path, agent_id: str, allowed: list[str]) -> YamlPolicyEngine:
    content = f"agent_id: {agent_id}\nallowed_tools:\n"
    for t in allowed:
        content += f"  - {t}\n"
    (tmp_path / f"{agent_id}.yaml").write_text(content)
    engine = YamlPolicyEngine()
    engine.load(tmp_path)
    return engine


def make_serialized(name: str) -> dict:
    return {"name": name}


# ---------------------------------------------------------------------------
# NavigationCallbackHandler
# ---------------------------------------------------------------------------


class TestNavigationCallbackHandlerInit:
    def test_generates_run_id_if_not_provided(self, tmp_path):
        engine = make_engine(tmp_path, "a", ["t1"])
        handler = NavigationCallbackHandler("a", engine)
        assert len(handler.run_id) == 36

    def test_uses_provided_run_id(self, tmp_path):
        engine = make_engine(tmp_path, "a", ["t1"])
        handler = NavigationCallbackHandler("a", engine, run_id="my-run-id")
        assert handler.run_id == "my-run-id"

    def test_raise_error_is_true(self, tmp_path):
        engine = make_engine(tmp_path, "a", ["t1"])
        handler = NavigationCallbackHandler("a", engine)
        assert handler.raise_error is True


class TestOnToolStart:
    def test_allowed_tool_does_not_raise(self, tmp_path, capsys):
        engine = make_engine(tmp_path, "a", ["fetch_data"])
        handler = NavigationCallbackHandler("a", engine)
        # Should not raise
        handler.on_tool_start(make_serialized("fetch_data"), "input")

    def test_blocked_tool_raises_policy_violation(self, tmp_path):
        engine = make_engine(tmp_path, "a", ["fetch_data"])
        handler = NavigationCallbackHandler("a", engine)
        with pytest.raises(PolicyViolationError) as exc_info:
            handler.on_tool_start(make_serialized("delete_record"), "input")
        assert exc_info.value.tool_name == "delete_record"
        assert exc_info.value.agent_id == "a"

    def test_logs_allowed_call(self, tmp_path, capsys):
        engine = make_engine(tmp_path, "a", ["fetch_data"])
        handler = NavigationCallbackHandler("a", engine)
        handler.on_tool_start(make_serialized("fetch_data"), "input")
        out = capsys.readouterr().out
        import json
        entry = json.loads(out.strip())
        assert entry["verdict"] == "ALLOWED"
        assert entry["tool"] == "fetch_data"

    def test_logs_blocked_call_before_raising(self, tmp_path, capsys):
        engine = make_engine(tmp_path, "a", ["fetch_data"])
        handler = NavigationCallbackHandler("a", engine)
        with pytest.raises(PolicyViolationError):
            handler.on_tool_start(make_serialized("delete_record"), "input")
        out = capsys.readouterr().out
        import json
        entry = json.loads(out.strip())
        assert entry["verdict"] == "BLOCKED"
        assert entry["tool"] == "delete_record"

    def test_falls_back_to_tool_name_key(self, tmp_path, capsys):
        """LangChain sometimes uses 'tool_name' instead of 'name'."""
        engine = make_engine(tmp_path, "a", ["fetch_data"])
        handler = NavigationCallbackHandler("a", engine)
        handler.on_tool_start({"tool_name": "fetch_data"}, "input")
        out = capsys.readouterr().out
        import json
        entry = json.loads(out.strip())
        assert entry["tool"] == "fetch_data"

    def test_unknown_tool_name_raises_and_logs(self, tmp_path, capsys):
        engine = make_engine(tmp_path, "a", ["fetch_data"])
        handler = NavigationCallbackHandler("a", engine)
        with pytest.raises(PolicyViolationError) as exc_info:
            handler.on_tool_start({}, "input")  # no name field
        assert exc_info.value.tool_name == "<unknown>"
        out = capsys.readouterr().out
        import json
        entry = json.loads(out.strip())
        assert entry["tool"] == "<unknown>"
        assert entry["verdict"] == "BLOCKED"

    def test_log_entry_includes_run_id(self, tmp_path, capsys):
        engine = make_engine(tmp_path, "a", ["fetch_data"])
        handler = NavigationCallbackHandler("a", engine, run_id="test-run-123")
        handler.on_tool_start(make_serialized("fetch_data"), "input")
        out = capsys.readouterr().out
        import json
        entry = json.loads(out.strip())
        assert entry["run_id"] == "test-run-123"


class TestNewRun:
    def test_returns_new_handler(self, tmp_path):
        engine = make_engine(tmp_path, "a", ["t1"])
        handler = NavigationCallbackHandler("a", engine)
        handler2 = handler.new_run()
        assert isinstance(handler2, NavigationCallbackHandler)

    def test_new_run_id_is_different(self, tmp_path):
        engine = make_engine(tmp_path, "a", ["t1"])
        handler = NavigationCallbackHandler("a", engine)
        handler2 = handler.new_run()
        assert handler.run_id != handler2.run_id


# ---------------------------------------------------------------------------
# NavigationTool
# ---------------------------------------------------------------------------


class TestNavigationTool:
    def test_exposes_underlying_tool_name(self, tmp_path):
        engine = make_engine(tmp_path, "a", ["fetch_data"])
        logger = MagicMock()
        underlying = make_fake_tool("fetch_data", "fetches data")
        nav_tool = NavigationTool(underlying, "a", engine, logger)
        assert nav_tool.name == "fetch_data"
        assert nav_tool.description == "fetches data"

    def test_requires_base_tool_instance(self, tmp_path):
        engine = make_engine(tmp_path, "a", ["fetch_data"])
        logger = MagicMock()
        with pytest.raises(TypeError, match="BaseTool instance"):
            NavigationTool(MagicMock(), "a", engine, logger)

    def test_run_calls_underlying_if_allowed(self, tmp_path):
        engine = make_engine(tmp_path, "a", ["fetch_data"])
        logger = MagicMock()
        underlying = make_fake_tool("fetch_data", return_value="result")
        nav_tool = NavigationTool(underlying, "a", engine, logger)
        result = nav_tool._run("arg1")
        assert result == "result"

    def test_run_raises_if_blocked(self, tmp_path):
        engine = make_engine(tmp_path, "a", ["fetch_data"])
        logger = MagicMock()
        underlying = make_fake_tool("delete_record", "deletes records")
        nav_tool = NavigationTool(underlying, "a", engine, logger)
        with pytest.raises(PolicyViolationError):
            nav_tool._run("arg1")

    def test_run_logs_allowed(self, tmp_path):
        engine = make_engine(tmp_path, "a", ["fetch_data"])
        logger = MagicMock()
        underlying = make_fake_tool("fetch_data")
        nav_tool = NavigationTool(underlying, "a", engine, logger)
        nav_tool._run()
        logger.log.assert_called_once()
        assert logger.log.call_args[1]["verdict"] == "ALLOWED"

    def test_run_logs_blocked(self, tmp_path):
        engine = make_engine(tmp_path, "a", ["fetch_data"])
        logger = MagicMock()
        underlying = make_fake_tool("delete_record", "deletes records")
        nav_tool = NavigationTool(underlying, "a", engine, logger)
        with pytest.raises(PolicyViolationError):
            nav_tool._run()
        logger.log.assert_called_once()
        assert logger.log.call_args[1]["verdict"] == "BLOCKED"

    @pytest.mark.asyncio
    async def test_arun_calls_underlying_if_allowed(self, tmp_path):
        engine = make_engine(tmp_path, "a", ["fetch_data"])
        logger = MagicMock()
        underlying = make_fake_tool("fetch_data", return_value="async_result")
        nav_tool = NavigationTool(underlying, "a", engine, logger)
        result = await nav_tool._arun("arg1")
        assert result == "async_result"

    @pytest.mark.asyncio
    async def test_arun_raises_if_blocked(self, tmp_path):
        engine = make_engine(tmp_path, "a", ["fetch_data"])
        logger = MagicMock()
        underlying = make_fake_tool("delete_record", "deletes")
        nav_tool = NavigationTool(underlying, "a", engine, logger)
        with pytest.raises(PolicyViolationError):
            await nav_tool._arun()
