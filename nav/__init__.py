"""
Agent Navigations — Runtime enforcement for AI agents.

Whitelist-first execution control. Define allowed tool calls per agent
in a YAML policy file. Anything not on the list is blocked before it runs.

Quickstart:

    # 1. Create policies/my-agent.yaml:
    #    agent_id: my-agent
    #    allowed_tools:
    #      - fetch_data
    #      - send_email

    # 2. Wrap your agent:
    from nav import NavigationCallbackHandler, YamlPolicyEngine, wrap_tools

    engine = YamlPolicyEngine()
    engine.load("./policies")

    # Option A: Registry-level (preferred — tools invisible to LLM)
    filtered_tools = wrap_tools(tools, agent_id="my-agent", engine=engine)
    agent = create_react_agent(llm, filtered_tools)

    # Option B: Callback handler (belt-and-suspenders)
    handler = NavigationCallbackHandler(agent_id="my-agent", engine=engine)
    try:
        result = agent.invoke(input, config={"callbacks": [handler]})
    except PolicyViolationError as e:
        print(f"Blocked: {e}")

See https://github.com/yourusername/agent-navigations for full docs.
"""

from .exceptions import (
    LogFailureError,
    NavigationError,
    PolicyChangedError,
    PolicyLoadError,
    PolicyViolationError,
)
from .handler import NavigationCallbackHandler, NavigationTool
from .logger import AuditLogger
from .policy import Policy, PolicyEngine, YamlPolicyEngine
from .registry import NavigationRegistry, make_run_id, wrap_tools

__version__ = "0.1.0"

__all__ = [
    # Primary API
    "wrap_tools",
    "NavigationCallbackHandler",
    "YamlPolicyEngine",
    "PolicyViolationError",
    # Secondary / advanced
    "NavigationRegistry",
    "NavigationTool",
    "AuditLogger",
    "PolicyEngine",
    "Policy",
    "make_run_id",
    # Exceptions
    "NavigationError",
    "PolicyLoadError",
    "PolicyChangedError",
    "LogFailureError",
    # Version
    "__version__",
]
