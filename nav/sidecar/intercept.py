"""Tool interception logic — strips blocked tools before the LLM sees them,
and optionally blocks any tool_calls that still appear in the response.

Two enforcement layers:

  1. PROACTIVE (always on): removes blocked tools from the request's ``tools``
     list before forwarding to the upstream LLM.  The model never knows the
     blocked tools exist, so it can't call them.  This works for both
     streaming and non-streaming responses.

  2. REACTIVE (default on, NAV_ENFORCE_REACTIVE=false to disable): scans the
     non-streaming response for tool_calls / tool_use blocks and replaces any
     blocked ones with a policy-violation text message.  This is the safety
     net for edge cases (e.g. model ignoring the stripped tools list).

Both layers emit audit log entries via AuditLogger.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from nav.logger import AuditLogger
    from nav.policy import PolicyEngine


# ---------------------------------------------------------------------------
# Proactive — strip blocked tools from the *request* body
# ---------------------------------------------------------------------------


def strip_blocked_tools_openai(
    body: dict,
    agent_id: str,
    engine: "PolicyEngine",
    logger: "AuditLogger",
    run_id: str,
) -> dict:
    """Remove blocked tools from an OpenAI-format request.

    OpenAI tools list shape::

        tools: [
          {
            "type": "function",
            "function": {"name": "fetch_data", "description": "...", "parameters": {...}}
          },
          ...
        ]
    """
    if "tools" not in body:
        return body

    allowed, blocked = [], []
    for tool in body["tools"]:
        name = _openai_tool_name(tool)
        if name and engine.is_allowed(agent_id, name):
            allowed.append(tool)
            logger.log(
                run_id=run_id,
                tool=name,
                verdict="ALLOWED",
                policy_hash=_safe_hash(engine, agent_id),
            )
        else:
            blocked.append(tool)
            logger.log(
                run_id=run_id,
                tool=name or "<unknown>",
                verdict="BLOCKED",
                policy_hash=_safe_hash(engine, agent_id),
            )

    result = dict(body)
    if allowed:
        result["tools"] = allowed
    else:
        # No tools remaining — remove key entirely so the LLM behaves normally
        result.pop("tools", None)
        result.pop("tool_choice", None)  # invalid without tools

    return result


def strip_blocked_tools_anthropic(
    body: dict,
    agent_id: str,
    engine: "PolicyEngine",
    logger: "AuditLogger",
    run_id: str,
) -> dict:
    """Remove blocked tools from an Anthropic-format request.

    Anthropic tools list shape::

        tools: [
          {"name": "fetch_data", "description": "...", "input_schema": {...}},
          ...
        ]
    """
    if "tools" not in body:
        return body

    allowed, blocked = [], []
    for tool in body["tools"]:
        name = tool.get("name", "")
        if name and engine.is_allowed(agent_id, name):
            allowed.append(tool)
            logger.log(
                run_id=run_id,
                tool=name,
                verdict="ALLOWED",
                policy_hash=_safe_hash(engine, agent_id),
            )
        else:
            blocked.append(tool)
            logger.log(
                run_id=run_id,
                tool=name or "<unknown>",
                verdict="BLOCKED",
                policy_hash=_safe_hash(engine, agent_id),
            )

    result = dict(body)
    if allowed:
        result["tools"] = allowed
    else:
        result.pop("tools", None)
        result.pop("tool_choice", None)

    return result


# ---------------------------------------------------------------------------
# Reactive — scan the *response* for blocked tool calls
# ---------------------------------------------------------------------------


def enforce_response_openai(
    response_body: dict,
    agent_id: str,
    engine: "PolicyEngine",
    logger: "AuditLogger",
    run_id: str,
) -> dict:
    """Intercept blocked tool_calls in an OpenAI chat/completions response.

    If any tool_call references a blocked tool, the entire choice's
    ``tool_calls`` list is cleared and a content message is injected
    explaining the policy violation.
    """
    choices = response_body.get("choices", [])
    modified = False

    for choice in choices:
        message = choice.get("message", {})
        tool_calls = message.get("tool_calls") or []
        blocked_names = []

        for tc in tool_calls:
            name = tc.get("function", {}).get("name", "")
            if name and not engine.is_allowed(agent_id, name):
                blocked_names.append(name)
                logger.log(
                    run_id=run_id,
                    tool=name,
                    verdict="BLOCKED",
                    policy_hash=_safe_hash(engine, agent_id),
                )

        if blocked_names:
            message["tool_calls"] = None
            message["content"] = (
                f"[nav-sidecar] Tool call(s) blocked by policy for agent '{agent_id}': "
                + ", ".join(blocked_names)
                + ". The operation was not executed."
            )
            message["role"] = "assistant"
            modified = True

    if modified:
        result = dict(response_body)
        result["choices"] = choices
        return result
    return response_body


def enforce_response_anthropic(
    response_body: dict,
    agent_id: str,
    engine: "PolicyEngine",
    logger: "AuditLogger",
    run_id: str,
) -> dict:
    """Intercept blocked tool_use blocks in an Anthropic messages response.

    Blocked tool_use content blocks are replaced with a text block
    describing the policy violation.
    """
    content = response_body.get("content", [])
    if not content:
        return response_body

    new_content = []
    modified = False

    for block in content:
        if block.get("type") == "tool_use":
            name = block.get("name", "")
            if name and not engine.is_allowed(agent_id, name):
                logger.log(
                    run_id=run_id,
                    tool=name,
                    verdict="BLOCKED",
                    policy_hash=_safe_hash(engine, agent_id),
                )
                new_content.append(
                    {
                        "type": "text",
                        "text": (
                            f"[nav-sidecar] Tool '{name}' blocked by policy for agent "
                            f"'{agent_id}'. The operation was not executed."
                        ),
                    }
                )
                modified = True
                continue
        new_content.append(block)

    if modified:
        result = dict(response_body)
        result["content"] = new_content
        result["stop_reason"] = "end_turn"  # tool_use stop_reason no longer valid
        return result
    return response_body


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _openai_tool_name(tool: dict) -> str:
    """Extract the function name from an OpenAI tool definition."""
    return tool.get("function", {}).get("name", "")


def _safe_hash(engine: "PolicyEngine", agent_id: str) -> str:
    try:
        return engine.get_policy_hash(agent_id)
    except Exception:
        return ""
