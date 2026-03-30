"""
Agent Navigations — Tool registry intercept.

Removes blocked tools from the tool list BEFORE the agent sees them.
This is the primary enforcement point.

Why registry-level (not callback-level):
    In ReAct / OpenAI Functions agents, the LLM reasons about available
    tools in its scratchpad. If a blocked tool appears in the tool list,
    the LLM may attempt to call it and receive a confusing error. By
    removing it from the registry, the tool is invisible to the LLM —
    it cannot attempt what it cannot see.

Data flow:

    all_tools = [fetch_loan_data, calculate_eligibility, delete_record]
                                         │
                           wrap_tools(tools, agent_id="loan-processor", engine)
                                         │
                      policy: allowed = {fetch_loan_data, calculate_eligibility}
                                         │
                   filtered = [fetch_loan_data, calculate_eligibility]
                                         │
                        agent.invoke(tools=filtered, ...)
                                         │
                    LLM never sees delete_record — cannot call it

The NavigationCallbackHandler (handler.py) acts as a secondary
belt-and-suspenders check for any tool call that somehow bypasses
registry filtering (e.g., internal LangChain calls, tool-calling tools).
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING

from .exceptions import PolicyViolationError
from .policy import PolicyEngine

if TYPE_CHECKING:
    from langchain_core.tools import BaseTool


def wrap_tools(
    tools: list["BaseTool"],
    agent_id: str,
    engine: PolicyEngine,
) -> list["BaseTool"]:
    """
    Return only the tools that the policy allows for agent_id.

    Blocked tools are silently removed — the LLM never knows they exist.
    This is intentional: if the LLM cannot see a tool, it cannot attempt
    to use it and hit a confusing error.

    Args:
        tools:     Full list of tools the agent would have access to.
        agent_id:  The agent whose policy to enforce.
        engine:    Shared PolicyEngine with loaded policies.

    Returns:
        Filtered list containing only policy-allowed tools.
        May be empty if all tools are blocked.
    """
    return [t for t in tools if engine.is_allowed(agent_id, t.name)]


class NavigationRegistry:
    """
    A tool registry that raises PolicyViolationError on blocked lookups.

    Use this as the secondary enforcement layer when you need to intercept
    at the lookup level rather than pre-filtering. Useful for dynamic
    tool selection where the tool list isn't known at construction time.

    Usage:
        registry = NavigationRegistry(agent_id, engine, logger, run_id)
        tool = registry[tool_name]  # raises PolicyViolationError if blocked
    """

    def __init__(
        self,
        agent_id: str,
        engine: PolicyEngine,
        logger: object,
        run_id: str | None = None,
    ) -> None:
        self._agent_id = agent_id
        self._engine = engine
        self._logger = logger
        self._run_id = run_id or str(uuid.uuid4())
        self._tools: dict[str, "BaseTool"] = {}

    def register(self, tools: list["BaseTool"]) -> None:
        """Add tools to the registry (no policy check at registration)."""
        for t in tools:
            self._tools[t.name] = t

    def __getitem__(self, tool_name: str) -> "BaseTool":
        """
        Look up a tool by name.

        Raises PolicyViolationError if the tool is blocked, after logging
        the blocked attempt to the audit log.
        """
        if not self._engine.is_allowed(self._agent_id, tool_name):
            # Log the blocked attempt before raising
            # (logger access via duck-typing to avoid circular import)
            policy_hash = _get_policy_hash(self._engine, self._agent_id)
            if hasattr(self._logger, "log"):
                self._logger.log(
                    run_id=self._run_id,
                    tool=tool_name,
                    verdict="BLOCKED",
                    policy_hash=policy_hash,
                )
            raise PolicyViolationError(tool_name, self._agent_id)

        tool = self._tools.get(tool_name)
        if tool is None:
            raise KeyError(f"Tool '{tool_name}' not found in registry")
        return tool


def make_run_id() -> str:
    """Generate a UUID for correlating all log entries in one agent invocation."""
    return str(uuid.uuid4())


def _get_policy_hash(engine: PolicyEngine, agent_id: str) -> str:
    """Extract the current policy hash for audit log entries."""
    try:
        from .policy import YamlPolicyEngine
        if isinstance(engine, YamlPolicyEngine):
            policy = engine._policies.get(agent_id)
            return policy._hash if policy else ""
    except Exception:
        pass
    return ""
