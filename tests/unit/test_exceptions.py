"""Unit tests for nav.exceptions."""

import pytest

from nav.exceptions import (
    LogFailureError,
    NavigationError,
    PolicyChangedError,
    PolicyLoadError,
    PolicyViolationError,
)


class TestPolicyViolationError:
    def test_message_contains_tool_and_agent(self):
        err = PolicyViolationError("delete_record", "loan-processor")
        assert "delete_record" in str(err)
        assert "loan-processor" in str(err)

    def test_attributes(self):
        err = PolicyViolationError("tool_x", "agent_y")
        assert err.tool_name == "tool_x"
        assert err.agent_id == "agent_y"

    def test_is_navigation_error(self):
        err = PolicyViolationError("t", "a")
        assert isinstance(err, NavigationError)

    def test_is_exception(self):
        err = PolicyViolationError("t", "a")
        assert isinstance(err, Exception)

    def test_can_be_caught_as_navigation_error(self):
        with pytest.raises(NavigationError):
            raise PolicyViolationError("t", "a")


class TestPolicyLoadError:
    def test_message_contains_reason(self):
        err = PolicyLoadError("file not found")
        assert "file not found" in str(err)

    def test_reason_attribute(self):
        err = PolicyLoadError("bad yaml")
        assert err.reason == "bad yaml"

    def test_is_navigation_error(self):
        assert isinstance(PolicyLoadError("r"), NavigationError)


class TestPolicyChangedError:
    def test_message_contains_agent_id(self):
        err = PolicyChangedError("my-agent")
        assert "my-agent" in str(err)

    def test_agent_id_attribute(self):
        err = PolicyChangedError("my-agent")
        assert err.agent_id == "my-agent"

    def test_is_navigation_error(self):
        assert isinstance(PolicyChangedError("a"), NavigationError)


class TestLogFailureError:
    def test_message_contains_reason(self):
        err = LogFailureError("disk full")
        assert "disk full" in str(err)

    def test_reason_attribute(self):
        err = LogFailureError("disk full")
        assert err.reason == "disk full"

    def test_is_navigation_error(self):
        assert isinstance(LogFailureError("r"), NavigationError)
