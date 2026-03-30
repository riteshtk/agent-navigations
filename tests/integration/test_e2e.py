"""
Integration tests for Agent Navigations — end-to-end enforcement paths.

These tests exercise the full stack: policy load → tool filtering →
handler callback → audit log.

Tests don't require a live LLM. They simulate agent tool invocations
by calling the handler directly and exercising wrap_tools filtering.
"""

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from nav import (
    NavigationCallbackHandler,
    PolicyViolationError,
    YamlPolicyEngine,
    wrap_tools,
)
from nav.logger import AuditLogger


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def policy_dir(tmp_path: Path) -> Path:
    """A policy directory with two agents."""
    (tmp_path / "loan-processor.yaml").write_text(
        "agent_id: loan-processor\n"
        "allowed_tools:\n"
        "  - fetch_loan_data\n"
        "  - calculate_eligibility\n"
        "  - send_approval_email\n"
    )
    (tmp_path / "data-analyst.yaml").write_text(
        "agent_id: data-analyst\n"
        "allowed_tools:\n"
        "  - read_report\n"
        "  - generate_summary\n"
    )
    return tmp_path


@pytest.fixture
def engine(policy_dir: Path) -> YamlPolicyEngine:
    e = YamlPolicyEngine()
    e.load(policy_dir)
    return e


# ---------------------------------------------------------------------------
# Path 1: Happy path — allowed tool passes through
# ---------------------------------------------------------------------------


class TestHappyPath:
    def test_wrap_tools_allows_listed_tool(self, engine, tmp_path):
        """Allowed tools survive the registry filter."""
        t_allowed = MagicMock()
        t_allowed.name = "fetch_loan_data"
        t_blocked = MagicMock()
        t_blocked.name = "delete_record"

        filtered = wrap_tools(
            [t_allowed, t_blocked],
            agent_id="loan-processor",
            engine=engine,
        )
        assert len(filtered) == 1
        assert filtered[0].name == "fetch_loan_data"

    def test_handler_logs_allowed_and_does_not_raise(self, engine, tmp_path, capsys):
        """Handler logs ALLOWED and does not raise for permitted tools."""
        log_dir = tmp_path / "logs"
        handler = NavigationCallbackHandler(
            agent_id="loan-processor",
            engine=engine,
            log_dir=str(log_dir),
            run_id="integration-run-1",
        )
        handler.on_tool_start({"name": "fetch_loan_data"}, "input")

        log_file = log_dir / "audit-loan-processor.jsonl"
        assert log_file.exists()
        entry = json.loads(log_file.read_text().strip())
        assert entry["verdict"] == "ALLOWED"
        assert entry["tool"] == "fetch_loan_data"
        assert entry["run_id"] == "integration-run-1"
        assert entry["agent_id"] == "loan-processor"
        assert "policy_hash" in entry
        assert "timestamp" in entry


# ---------------------------------------------------------------------------
# Path 2: Blocked tool — full enforcement and audit trail
# ---------------------------------------------------------------------------


class TestBlockedToolEnforcement:
    def test_blocked_tool_raises_with_audit_entry(self, engine, tmp_path):
        """Blocked tool raises PolicyViolationError AND writes BLOCKED to audit log."""
        log_dir = tmp_path / "logs"
        handler = NavigationCallbackHandler(
            agent_id="loan-processor",
            engine=engine,
            log_dir=str(log_dir),
            run_id="integration-run-2",
        )
        with pytest.raises(PolicyViolationError) as exc_info:
            handler.on_tool_start({"name": "delete_user_record"}, "input")

        assert exc_info.value.tool_name == "delete_user_record"
        assert exc_info.value.agent_id == "loan-processor"

        log_file = log_dir / "audit-loan-processor.jsonl"
        entry = json.loads(log_file.read_text().strip())
        assert entry["verdict"] == "BLOCKED"
        assert entry["tool"] == "delete_user_record"
        assert entry["run_id"] == "integration-run-2"

    def test_wrap_tools_removes_blocked_before_llm_sees_it(self, engine):
        """wrap_tools silently drops blocked tools — LLM never sees them."""
        tools = [
            MagicMock(name_attr) for name_attr in [
                "fetch_loan_data", "delete_user_record", "admin_override"
            ]
        ]
        for tool, name in zip(tools, ["fetch_loan_data", "delete_user_record", "admin_override"]):
            tool.name = name

        filtered = wrap_tools(tools, agent_id="loan-processor", engine=engine)
        filtered_names = [t.name for t in filtered]
        assert "fetch_loan_data" in filtered_names
        assert "delete_user_record" not in filtered_names
        assert "admin_override" not in filtered_names


# ---------------------------------------------------------------------------
# Path 3: Policy tamper detection
# ---------------------------------------------------------------------------


class TestPolicyTamperDetection:
    def test_mid_run_policy_change_raises_policy_changed_error(
        self, policy_dir: Path, tmp_path
    ):
        """PolicyChangedError raised if policy file changes after load."""
        from nav.exceptions import PolicyChangedError

        engine = YamlPolicyEngine()
        engine.load(policy_dir)

        # Verify it works before tamper
        assert engine.is_allowed("loan-processor", "fetch_loan_data") is True

        # Tamper: add a new tool to the policy file
        policy_file = policy_dir / "loan-processor.yaml"
        original = policy_file.read_text()
        policy_file.write_text(original + "  - admin_override\n")

        with pytest.raises(PolicyChangedError) as exc_info:
            engine.is_allowed("loan-processor", "fetch_loan_data")

        assert exc_info.value.agent_id == "loan-processor"


# ---------------------------------------------------------------------------
# Path 4: Multi-agent concurrent audit isolation
# ---------------------------------------------------------------------------


class TestMultiAgentAuditIsolation:
    def test_separate_log_files_per_agent(self, engine, tmp_path):
        """Each agent writes to its own audit file — no cross-contamination."""
        log_dir = tmp_path / "logs"

        handler_loan = NavigationCallbackHandler(
            agent_id="loan-processor",
            engine=engine,
            log_dir=str(log_dir),
            run_id="run-loan",
        )
        handler_analyst = NavigationCallbackHandler(
            agent_id="data-analyst",
            engine=engine,
            log_dir=str(log_dir),
            run_id="run-analyst",
        )

        handler_loan.on_tool_start({"name": "fetch_loan_data"}, "input")
        handler_analyst.on_tool_start({"name": "read_report"}, "input")

        loan_log = log_dir / "audit-loan-processor.jsonl"
        analyst_log = log_dir / "audit-data-analyst.jsonl"

        assert loan_log.exists()
        assert analyst_log.exists()

        loan_entry = json.loads(loan_log.read_text().strip())
        analyst_entry = json.loads(analyst_log.read_text().strip())

        assert loan_entry["agent_id"] == "loan-processor"
        assert loan_entry["run_id"] == "run-loan"
        assert analyst_entry["agent_id"] == "data-analyst"
        assert analyst_entry["run_id"] == "run-analyst"

    def test_agents_cannot_call_each_others_tools(self, engine, tmp_path):
        """loan-processor cannot call data-analyst's tools and vice versa."""
        log_dir = tmp_path / "logs"
        handler = NavigationCallbackHandler(
            agent_id="loan-processor",
            engine=engine,
            log_dir=str(log_dir),
        )
        with pytest.raises(PolicyViolationError):
            handler.on_tool_start({"name": "read_report"}, "input")
