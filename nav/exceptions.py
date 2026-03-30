"""
Agent Navigations — Exception hierarchy.

All exceptions are typed so callers can catch specific failure modes
without catching the base Exception accidentally.
"""


class NavigationError(Exception):
    """Base class for all agent-navigations exceptions."""


class PolicyViolationError(NavigationError):
    """
    Raised when an agent attempts to call a tool not in its policy whitelist.

    The tool call is blocked before execution — not logged after.
    """

    def __init__(self, tool_name: str, agent_id: str) -> None:
        self.tool_name = tool_name
        self.agent_id = agent_id
        super().__init__(
            f"Agent '{agent_id}' attempted blocked tool '{tool_name}'. "
            f"Add '{tool_name}' to policies/{agent_id}.yaml to allow it."
        )


class PolicyLoadError(NavigationError):
    """
    Raised when a policy file cannot be loaded or is invalid.

    Fail loud at startup — not silently at runtime.
    """

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(f"Policy load failed: {reason}")


class PolicyChangedError(NavigationError):
    """
    Raised when a policy file changes on disk during an agent run.

    This is an OPERATIONAL SAFETY guard — it catches accidental mid-run
    edits by human operators. It is not a security boundary (an adversarial
    actor who controls the filesystem can restart the process).

    Recovery: restart the agent with the updated policy.
    """

    def __init__(self, agent_id: str) -> None:
        self.agent_id = agent_id
        super().__init__(
            f"Policy file for agent '{agent_id}' changed during run. "
            f"Restart the agent to pick up the new policy."
        )


class LogFailureError(NavigationError):
    """
    Raised when the audit log cannot be written after retries.

    The audit log IS the compliance guarantee. If we cannot record what
    the agent did, we cannot attest to it — so we block the tool call.
    """

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(f"Audit log write failed: {reason}")
