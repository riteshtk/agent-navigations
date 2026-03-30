"""Unit tests for nav.logger — AuditLogger."""

import json
import sys
import time
from io import StringIO
from pathlib import Path
from unittest.mock import patch, MagicMock

import pytest

from nav.exceptions import LogFailureError
from nav.logger import AuditLogger, _now_iso


# ---------------------------------------------------------------------------
# _now_iso
# ---------------------------------------------------------------------------


class TestNowIso:
    def test_format(self):
        ts = _now_iso()
        # e.g. 2026-03-30T10:14:05Z
        assert len(ts) == 20
        assert ts.endswith("Z")
        assert ts[4] == "-"
        assert ts[7] == "-"
        assert ts[10] == "T"
        assert ts[13] == ":"
        assert ts[16] == ":"


# ---------------------------------------------------------------------------
# AuditLogger — stdout mode (log_dir=None)
# ---------------------------------------------------------------------------


class TestAuditLoggerStdout:
    def test_writes_valid_json_to_stdout(self, capsys):
        logger = AuditLogger(agent_id="test-agent", log_dir=None)
        logger.log(
            run_id="abc-123",
            tool="fetch_data",
            verdict="ALLOWED",
            policy_hash="deadbeef",
        )
        captured = capsys.readouterr()
        entry = json.loads(captured.out.strip())
        assert entry["run_id"] == "abc-123"
        assert entry["agent_id"] == "test-agent"
        assert entry["tool"] == "fetch_data"
        assert entry["verdict"] == "ALLOWED"
        assert entry["policy_hash"] == "deadbeef"
        assert "timestamp" in entry

    def test_writes_blocked_verdict(self, capsys):
        logger = AuditLogger(agent_id="test-agent", log_dir=None)
        logger.log(
            run_id="xyz",
            tool="delete_record",
            verdict="BLOCKED",
            policy_hash="abc123",
        )
        captured = capsys.readouterr()
        entry = json.loads(captured.out.strip())
        assert entry["verdict"] == "BLOCKED"

    def test_raises_log_failure_on_stdout_error(self):
        logger = AuditLogger(agent_id="test-agent", log_dir=None)
        with patch("sys.stdout") as mock_stdout:
            mock_stdout.write.side_effect = OSError("broken pipe")
            with pytest.raises(LogFailureError, match="stdout write failed"):
                logger.log(
                    run_id="r",
                    tool="t",
                    verdict="ALLOWED",
                    policy_hash="",
                )


# ---------------------------------------------------------------------------
# AuditLogger — file mode
# ---------------------------------------------------------------------------


class TestAuditLoggerFile:
    def test_creates_log_dir(self, tmp_path):
        log_dir = tmp_path / "logs" / "nested"
        logger = AuditLogger(agent_id="test-agent", log_dir=log_dir)
        assert log_dir.exists()

    def test_writes_to_correct_file(self, tmp_path):
        logger = AuditLogger(agent_id="loan-processor", log_dir=tmp_path)
        logger.log(run_id="r1", tool="fetch_data", verdict="ALLOWED", policy_hash="h1")
        log_file = tmp_path / "audit-loan-processor.jsonl"
        assert log_file.exists()

    def test_appends_jsonl_entries(self, tmp_path):
        logger = AuditLogger(agent_id="a", log_dir=tmp_path)
        logger.log(run_id="r1", tool="t1", verdict="ALLOWED", policy_hash="h")
        logger.log(run_id="r2", tool="t2", verdict="BLOCKED", policy_hash="h")
        lines = (tmp_path / "audit-a.jsonl").read_text().splitlines()
        assert len(lines) == 2
        e1 = json.loads(lines[0])
        e2 = json.loads(lines[1])
        assert e1["tool"] == "t1"
        assert e2["tool"] == "t2"

    def test_entry_schema(self, tmp_path):
        logger = AuditLogger(agent_id="a", log_dir=tmp_path)
        logger.log(run_id="run-xyz", tool="my_tool", verdict="BLOCKED", policy_hash="sha256abc")
        line = (tmp_path / "audit-a.jsonl").read_text().strip()
        entry = json.loads(line)
        assert set(entry.keys()) == {"run_id", "agent_id", "tool", "verdict", "policy_hash", "timestamp"}

    def test_raises_log_failure_after_all_retries(self, tmp_path):
        logger = AuditLogger(agent_id="a", log_dir=tmp_path)
        with patch("pathlib.Path.open", side_effect=OSError("disk full")):
            with patch("time.sleep"):  # don't actually sleep in tests
                with pytest.raises(LogFailureError, match="Cannot write"):
                    logger.log(run_id="r", tool="t", verdict="ALLOWED", policy_hash="")

    def test_retries_before_raising(self, tmp_path):
        logger = AuditLogger(agent_id="a", log_dir=tmp_path)
        open_call_count = [0]
        original_open = Path.open

        def flaky_open(self_path, *args, **kwargs):
            open_call_count[0] += 1
            if open_call_count[0] < 3:
                raise OSError("transient error")
            return original_open(self_path, *args, **kwargs)

        with patch("pathlib.Path.open", flaky_open):
            with patch("time.sleep"):
                logger.log(run_id="r", tool="t", verdict="ALLOWED", policy_hash="")

        assert open_call_count[0] == 3  # failed twice, succeeded on third

    def test_no_extra_newlines(self, tmp_path):
        logger = AuditLogger(agent_id="a", log_dir=tmp_path)
        logger.log(run_id="r", tool="t", verdict="ALLOWED", policy_hash="")
        content = (tmp_path / "audit-a.jsonl").read_text()
        assert content.count("\n") == 1  # exactly one trailing newline
