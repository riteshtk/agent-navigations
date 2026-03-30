# Agent Navigations

**Whitelist-first execution control for AI agents.**

Like Google Maps for your agents: define the permitted steps (the route), and anything outside that route is blocked before it executes. Not logged after. Blocked before.

```
pip install agent-navigations
```

## The problem

You're running AI agents in production. You have no reliable way to enforce what those agents can do. LangChain's `allowed_tools` lists are opt-in and can be bypassed. Guardrails fire after the fact. An agent goes rogue in a compliance context and you're the one who has to explain it.

Agent Navigations is a runtime enforcement layer. Define allowed tool calls per agent in a YAML policy file. If a tool call isn't on the list, it's blocked before execution. Full stop.

## Quickstart

**1. Create a policy file** (`policies/loan-processor.yaml`):

```yaml
agent_id: loan-processor
allowed_tools:
  - fetch_loan_data
  - calculate_eligibility
  - send_approval_email
# Everything else: BLOCKED
```

**2. Wrap your agent** (no changes to tools, prompts, or chains):

```python
from nav import YamlPolicyEngine, wrap_tools, NavigationCallbackHandler, PolicyViolationError

# Load policies once at startup
engine = YamlPolicyEngine()
engine.load("./policies")

# Option A: Registry-level (preferred)
# Blocked tools are invisible to the LLM — it cannot attempt what it cannot see.
filtered_tools = wrap_tools(tools, agent_id="loan-processor", engine=engine)
agent = create_react_agent(llm, filtered_tools)

# Option B: Callback handler (belt-and-suspenders)
handler = NavigationCallbackHandler(agent_id="loan-processor", engine=engine)

try:
    result = agent.invoke(input, config={"callbacks": [handler]})
except PolicyViolationError as e:
    print(f"Blocked: {e}")
```

**3. Read the audit log** (`logs/audit-loan-processor.jsonl`):

```json
{"run_id": "a3f2c1d0-8e4b-4f1a-9c2d-7b5e3f8a1c0d", "agent_id": "loan-processor", "tool": "delete_user_record", "verdict": "BLOCKED", "policy_hash": "sha256...", "timestamp": "2026-03-30T10:14:05Z"}
```

That's it. One try/except around `agent.invoke()`. No changes to your agent business logic.

## How it works

**Registry-level intercept (primary):** `wrap_tools()` removes blocked tools from the tool list before the agent is constructed. The LLM never sees them. In ReAct and OpenAI Functions agents, the LLM reasons about available tools in its scratchpad — if a blocked tool doesn't appear there, it cannot attempt to call it.

**Callback handler (secondary):** `NavigationCallbackHandler` fires on every `on_tool_start` event as a belt-and-suspenders check. Catches any tool call that bypasses registry filtering.

**Audit log as compliance artifact:** Every tool call — allowed or blocked — is written to a structured JSON log with a stable `run_id` for correlating entries across concurrent agent runs, and a `policy_hash` (sha256) for self-attesting compliance.

**Operational safety:** Policy file hash is checked on every tool call. If the file changes mid-run (accidental human edit), `PolicyChangedError` is raised immediately. Restart the agent to pick up the new policy.

## Multi-agent setup

One policy file per agent. One engine instance shared across all agents:

```python
engine = YamlPolicyEngine()
engine.load("./policies")  # loads all *.yaml files

# Each agent gets its own handler with its agent_id
handler_a = NavigationCallbackHandler(agent_id="loan-processor", engine=engine, log_dir="./logs")
handler_b = NavigationCallbackHandler(agent_id="data-analyst", engine=engine, log_dir="./logs")

# Logs go to separate files:
# logs/audit-loan-processor.jsonl
# logs/audit-data-analyst.jsonl
```

## Policy file format

```yaml
agent_id: <id>          # must match filename (without .yaml)
allowed_tools:
  - tool_name_1
  - tool_name_2
  # add more as needed
```

Rules:
- `agent_id` must match the filename (e.g., `loan-processor.yaml` → `agent_id: loan-processor`)
- `allowed_tools` must be non-empty — an agent with no allowed tools can do nothing
- Everything not listed is blocked by default

## Exception hierarchy

```
NavigationError
├── PolicyViolationError    # blocked tool call (agent_id, tool_name attributes)
├── PolicyLoadError         # bad policy file at startup
├── PolicyChangedError      # policy file changed mid-run (operational safety)
└── LogFailureError         # audit log write failed after 3 retries
```

## Requirements

- Python 3.10+
- langchain-core >= 0.2.0
- PyYAML >= 6.0

## License

MIT
