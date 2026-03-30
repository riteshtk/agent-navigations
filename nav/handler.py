"""
Agent Navigations — LangChain callback handler (secondary enforcement).

This is the belt-and-suspenders layer. The registry (registry.py) is the
primary enforcement point — it removes blocked tools from the tool list
before the LLM sees them. This handler catches anything that bypasses
registry filtering (e.g., internal LangChain calls, tool-calling tools,
or frameworks that don't use wrap_tools).

Requires langchain>=0.2.0.

Usage:
    engine = YamlPolicyEngine()
    engine.load("./policies")

    handler = NavigationCallbackHandler(
        agent_id="loan-processor",
        engine=engine,
        log_dir="./logs",   # None → stdout
    )

    agent.invoke(input, config={"callbacks": [handler]})

Each agent invocation gets a fresh run_id (UUID) that appears in every
log entry for that run — required for correlating blocked calls across
concurrent multi-agent deployments.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any

from langchain_core.callbacks import BaseCallbackHandler

from .exceptions import PolicyViolationError
from .logger import AuditLogger
from .policy import PolicyEngine

if TYPE_CHECKING:
    pass


class NavigationCallbackHandler(BaseCallbackHandler):
    """
    Secondary enforcement: block tool calls not in the agent's policy.

    Fires on every on_tool_start event. If the tool is blocked, logs the
    attempt and raises PolicyViolationError before the tool executes.

    Args:
        agent_id:  The agent this handler belongs to.
        engine:    Shared PolicyEngine with loaded policies.
        log_dir:   Directory for audit files. None → stdout (dev mode).
        run_id:    Optional run UUID. Auto-generated if not provided.
                   Pass an explicit run_id to correlate handler logs with
                   registry logs in the same agent invocation.
    """

    raise_error: bool = True  # LangChain: re-raise exceptions from callbacks

    def __init__(
        self,
        agent_id: str,
        engine: PolicyEngine,
        log_dir: str | None = None,
        run_id: str | None = None,
    ) -> None:
        super().__init__()
        self._agent_id = agent_id
        self._engine = engine
        self._logger = AuditLogger(agent_id=agent_id, log_dir=log_dir)
        self._run_id = run_id or str(uuid.uuid4())

    # ------------------------------------------------------------------
    # LangChain callback
    # ------------------------------------------------------------------

    def on_tool_start(
        self,
        serialized: dict[str, Any],
        input_str: str,
        **kwargs: Any,
    ) -> None:
        """
        Called by LangChain before a tool executes.

        Extracts the tool name from the serialized dict (LangChain 0.2.x
        uses "name"; some older versions use "tool_name" — try both).

        Logs ALLOWED or BLOCKED, then raises PolicyViolationError if blocked.
        """
        tool_name = serialized.get("name") or serialized.get("tool_name") or ""

        if not tool_name:
            # Cannot determine tool name — fail safe: block and log.
            self._logger.log(
                run_id=self._run_id,
                tool="<unknown>",
                verdict="BLOCKED",
                policy_hash="",
            )
            raise PolicyViolationError("<unknown>", self._agent_id)

        policy_hash = _get_policy_hash(self._engine, self._agent_id)
        allowed = self._engine.is_allowed(self._agent_id, tool_name)
        verdict = "ALLOWED" if allowed else "BLOCKED"

        self._logger.log(
            run_id=self._run_id,
            tool=tool_name,
            verdict=verdict,
            policy_hash=policy_hash,
        )

        if not allowed:
            raise PolicyViolationError(tool_name, self._agent_id)

    # ------------------------------------------------------------------
    # Public helpers
    # ------------------------------------------------------------------

    @property
    def run_id(self) -> str:
        """The run UUID for this handler instance."""
        return self._run_id

    def new_run(self) -> "NavigationCallbackHandler":
        """
        Return a copy of this handler with a fresh run_id.

        Use when re-invoking the same agent for a second independent task —
        keeps audit log entries for distinct invocations separate.

        Example:
            handler = NavigationCallbackHandler(agent_id, engine)
            result1 = agent.invoke(input1, config={"callbacks": [handler]})
            handler2 = handler.new_run()
            result2 = agent.invoke(input2, config={"callbacks": [handler2]})
        """
        return NavigationCallbackHandler(
            agent_id=self._agent_id,
            engine=self._engine,
            log_dir=str(self._logger.log_dir) if self._logger.log_dir else None,
            run_id=str(uuid.uuid4()),
        )


# ------------------------------------------------------------------
# NavigationTool — alternative intercept for dynamic tool selection
# ------------------------------------------------------------------


class NavigationTool:
    """
    Wrap any BaseTool with policy enforcement at call time.

    Inherits from BaseTool via composition wrapping so LangChain agents
    accept it without type errors. The wrapper forwards name/description
    from the underlying tool and delegates _run/_arun after the policy check.

    Use this as an alternative to NavigationCallbackHandler when the agent
    uses dynamic tool selection (ReAct, OpenAI Functions) and you need the
    intercept to happen at the tool boundary rather than the callback boundary.

    Example:
        tools = [NavigationTool(t, agent_id, engine, logger) for t in raw_tools]
        agent = create_react_agent(llm, tools)

    Note: wrap_tools() in registry.py is the preferred primary enforcement.
    NavigationTool is useful when you need per-tool audit logging even for
    ALLOWED calls, or when the framework doesn't support callback injection.
    """

    def __init__(
        self,
        tool: Any,  # BaseTool
        agent_id: str,
        engine: PolicyEngine,
        logger: AuditLogger,
        run_id: str | None = None,
    ) -> None:
        from langchain_core.tools import BaseTool as _BaseTool  # lazy import

        self._tool = tool
        self._agent_id = agent_id
        self._engine = engine
        self._logger = logger
        self._run_id = run_id or str(uuid.uuid4())

        # Expose the underlying tool's metadata so LangChain sees it correctly.
        self.name: str = tool.name
        self.description: str = tool.description

        # Validate the wrapped tool is actually a BaseTool so callers get a
        # clear error at construction time, not a cryptic failure later.
        if not isinstance(tool, _BaseTool):
            raise TypeError(
                f"NavigationTool requires a langchain_core.tools.BaseTool instance, "
                f"got {type(tool).__name__}. Pass your BaseTool subclass directly."
            )

    def _run(self, *args: Any, **kwargs: Any) -> Any:
        """Execute the tool after policy check."""
        policy_hash = _get_policy_hash(self._engine, self._agent_id)
        allowed = self._engine.is_allowed(self._agent_id, self.name)
        verdict = "ALLOWED" if allowed else "BLOCKED"

        self._logger.log(
            run_id=self._run_id,
            tool=self.name,
            verdict=verdict,
            policy_hash=policy_hash,
        )

        if not allowed:
            raise PolicyViolationError(self.name, self._agent_id)

        return self._tool._run(*args, **kwargs)

    async def _arun(self, *args: Any, **kwargs: Any) -> Any:
        """Async execute the tool after policy check.

        Note: self._logger.log() is synchronous I/O. In an async context it
        will block the event loop briefly. For high-throughput async usage,
        wrap the log call with asyncio.to_thread().
        """
        policy_hash = _get_policy_hash(self._engine, self._agent_id)
        allowed = self._engine.is_allowed(self._agent_id, self.name)
        verdict = "ALLOWED" if allowed else "BLOCKED"

        self._logger.log(
            run_id=self._run_id,
            tool=self.name,
            verdict=verdict,
            policy_hash=policy_hash,
        )

        if not allowed:
            raise PolicyViolationError(self.name, self._agent_id)

        return await self._tool._arun(*args, **kwargs)


# ------------------------------------------------------------------
# Internal helpers
# ------------------------------------------------------------------


def _get_policy_hash(engine: PolicyEngine, agent_id: str) -> str:
    """Extract the current policy hash for audit log entries.

    Uses the PolicyEngine.get_policy_hash() interface so the lock is held
    correctly and no private state is accessed by callers.
    """
    try:
        return engine.get_policy_hash(agent_id)
    except Exception:
        return ""
