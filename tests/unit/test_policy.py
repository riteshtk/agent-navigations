"""Unit tests for nav.policy — YamlPolicyEngine and Policy."""

import textwrap
from pathlib import Path
from unittest.mock import patch

import pytest

from nav.exceptions import PolicyChangedError, PolicyLoadError
from nav.policy import Policy, YamlPolicyEngine, _file_hash


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def write_policy(tmp_path: Path, agent_id: str, tools: list[str]) -> Path:
    """Write a valid policy YAML file to tmp_path and return the path."""
    content = f"agent_id: {agent_id}\nallowed_tools:\n"
    for t in tools:
        content += f"  - {t}\n"
    p = tmp_path / f"{agent_id}.yaml"
    p.write_text(content)
    return p


# ---------------------------------------------------------------------------
# _file_hash
# ---------------------------------------------------------------------------


class TestFileHash:
    def test_returns_hex_string(self, tmp_path):
        f = tmp_path / "test.txt"
        f.write_bytes(b"hello")
        h = _file_hash(f)
        assert len(h) == 64  # sha256 hex
        assert all(c in "0123456789abcdef" for c in h)

    def test_returns_sentinel_on_missing_file(self, tmp_path):
        from nav.policy import _MISSING_FILE_SENTINEL
        h = _file_hash(tmp_path / "nonexistent.txt")
        assert h == _MISSING_FILE_SENTINEL

    def test_different_content_different_hash(self, tmp_path):
        f1 = tmp_path / "a.txt"
        f2 = tmp_path / "b.txt"
        f1.write_bytes(b"hello")
        f2.write_bytes(b"world")
        assert _file_hash(f1) != _file_hash(f2)


# ---------------------------------------------------------------------------
# Policy
# ---------------------------------------------------------------------------


class TestPolicy:
    def test_allowed_tools_is_frozenset(self, tmp_path):
        path = write_policy(tmp_path, "a", ["tool1", "tool2"])
        p = Policy("a", frozenset(["tool1", "tool2"]), path)
        assert isinstance(p.allowed_tools, frozenset)

    def test_hash_matches_file(self, tmp_path):
        path = write_policy(tmp_path, "a", ["tool1"])
        p = Policy("a", frozenset(["tool1"]), path)
        assert p._hash == _file_hash(path)

    def test_check_changed_raises_if_file_modified(self, tmp_path):
        path = write_policy(tmp_path, "a", ["tool1"])
        p = Policy("a", frozenset(["tool1"]), path)
        # Modify the file
        path.write_text("agent_id: a\nallowed_tools:\n  - tool1\n  - tool2\n")
        with pytest.raises(PolicyChangedError) as exc_info:
            p.check_changed()
        assert exc_info.value.agent_id == "a"

    def test_check_changed_passes_if_unchanged(self, tmp_path):
        path = write_policy(tmp_path, "a", ["tool1"])
        p = Policy("a", frozenset(["tool1"]), path)
        p.check_changed()  # Should not raise


# ---------------------------------------------------------------------------
# YamlPolicyEngine.load
# ---------------------------------------------------------------------------


class TestYamlPolicyEngineLoad:
    def test_loads_valid_policy(self, tmp_path):
        write_policy(tmp_path, "loan-processor", ["fetch_loan_data", "send_email"])
        engine = YamlPolicyEngine()
        engine.load(tmp_path)
        assert "loan-processor" in engine.agent_ids()

    def test_raises_if_directory_missing(self, tmp_path):
        engine = YamlPolicyEngine()
        with pytest.raises(PolicyLoadError, match="not found"):
            engine.load(tmp_path / "nonexistent")

    def test_raises_if_no_yaml_files(self, tmp_path):
        engine = YamlPolicyEngine()
        with pytest.raises(PolicyLoadError, match="No policy files"):
            engine.load(tmp_path)

    def test_raises_on_invalid_yaml(self, tmp_path):
        bad = tmp_path / "bad-agent.yaml"
        bad.write_text("agent_id: [not a string\n")
        engine = YamlPolicyEngine()
        with pytest.raises(PolicyLoadError, match="Invalid YAML"):
            engine.load(tmp_path)

    def test_raises_if_agent_id_missing(self, tmp_path):
        bad = tmp_path / "my-agent.yaml"
        bad.write_text("allowed_tools:\n  - tool1\n")
        engine = YamlPolicyEngine()
        with pytest.raises(PolicyLoadError, match="missing or invalid 'agent_id'"):
            engine.load(tmp_path)

    def test_raises_if_agent_id_mismatches_filename(self, tmp_path):
        bad = tmp_path / "my-agent.yaml"
        bad.write_text("agent_id: other-agent\nallowed_tools:\n  - tool1\n")
        engine = YamlPolicyEngine()
        with pytest.raises(PolicyLoadError, match="does not match filename"):
            engine.load(tmp_path)

    def test_raises_if_allowed_tools_empty(self, tmp_path):
        bad = tmp_path / "my-agent.yaml"
        bad.write_text("agent_id: my-agent\nallowed_tools: []\n")
        engine = YamlPolicyEngine()
        with pytest.raises(PolicyLoadError, match="empty"):
            engine.load(tmp_path)

    def test_raises_if_allowed_tools_missing(self, tmp_path):
        bad = tmp_path / "my-agent.yaml"
        bad.write_text("agent_id: my-agent\n")
        engine = YamlPolicyEngine()
        with pytest.raises(PolicyLoadError, match="missing or empty"):
            engine.load(tmp_path)

    def test_raises_if_allowed_tools_not_list(self, tmp_path):
        bad = tmp_path / "my-agent.yaml"
        bad.write_text("agent_id: my-agent\nallowed_tools: tool1\n")
        engine = YamlPolicyEngine()
        with pytest.raises(PolicyLoadError, match="must be a list"):
            engine.load(tmp_path)

    def test_raises_if_allowed_tools_has_non_string(self, tmp_path):
        bad = tmp_path / "my-agent.yaml"
        bad.write_text("agent_id: my-agent\nallowed_tools:\n  - 42\n")
        engine = YamlPolicyEngine()
        with pytest.raises(PolicyLoadError, match="must be strings"):
            engine.load(tmp_path)

    def test_raises_on_duplicate_agent_id(self, tmp_path):
        # Two files with same agent_id — shouldn't be possible with filename
        # matching, but test the dedup check with patched parsing
        write_policy(tmp_path, "agent-a", ["tool1"])
        write_policy(tmp_path, "agent-b", ["tool2"])
        engine = YamlPolicyEngine()
        # Patch _load_one to return duplicate agent_id
        original_load_one = engine._load_one

        call_count = [0]

        def patched(path):
            call_count[0] += 1
            p = original_load_one(path)
            # Force duplicate agent_id on second call
            if call_count[0] == 2:
                from nav.policy import Policy
                return Policy("agent-a", frozenset(["tool2"]), path)
            return p

        engine._load_one = patched
        with pytest.raises(PolicyLoadError, match="Duplicate agent_id"):
            engine.load(tmp_path)

    def test_loads_multiple_agents(self, tmp_path):
        write_policy(tmp_path, "agent-a", ["tool1"])
        write_policy(tmp_path, "agent-b", ["tool2"])
        engine = YamlPolicyEngine()
        engine.load(tmp_path)
        assert set(engine.agent_ids()) == {"agent-a", "agent-b"}


# ---------------------------------------------------------------------------
# YamlPolicyEngine.is_allowed
# ---------------------------------------------------------------------------


class TestYamlPolicyEngineIsAllowed:
    def test_allowed_tool_returns_true(self, tmp_path):
        write_policy(tmp_path, "agent-a", ["fetch_data", "send_email"])
        engine = YamlPolicyEngine()
        engine.load(tmp_path)
        assert engine.is_allowed("agent-a", "fetch_data") is True

    def test_blocked_tool_returns_false(self, tmp_path):
        write_policy(tmp_path, "agent-a", ["fetch_data"])
        engine = YamlPolicyEngine()
        engine.load(tmp_path)
        assert engine.is_allowed("agent-a", "delete_record") is False

    def test_empty_tool_name_returns_false(self, tmp_path):
        write_policy(tmp_path, "agent-a", ["fetch_data"])
        engine = YamlPolicyEngine()
        engine.load(tmp_path)
        assert engine.is_allowed("agent-a", "") is False

    def test_unknown_agent_raises_policy_load_error(self, tmp_path):
        write_policy(tmp_path, "agent-a", ["fetch_data"])
        engine = YamlPolicyEngine()
        engine.load(tmp_path)
        with pytest.raises(PolicyLoadError, match="No policy loaded"):
            engine.is_allowed("nonexistent-agent", "fetch_data")

    def test_raises_if_policy_file_changed(self, tmp_path):
        path = write_policy(tmp_path, "agent-a", ["fetch_data"])
        engine = YamlPolicyEngine()
        engine.load(tmp_path)
        # Modify the file after load
        path.write_text("agent_id: agent-a\nallowed_tools:\n  - fetch_data\n  - extra\n")
        with pytest.raises(PolicyChangedError):
            engine.is_allowed("agent-a", "fetch_data")
