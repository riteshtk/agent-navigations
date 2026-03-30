"""
Agent Navigations — Policy engine.

Defines the PolicyEngine abstract base class and the YAML-backed
implementation. One shared engine instance serves all agents in a process.

Data flow:
    policies/<agent_id>.yaml
           │
           ▼
    YamlPolicyEngine.load(policy_dir)
           │  validates schema, checks uniqueness
           ▼
    engine.is_allowed(agent_id, tool_name) → bool
           │  checks hash on every call (operational safety)
           ▼
    NavigationCallbackHandler / NavigationRegistry
"""

from __future__ import annotations

import hashlib
import threading
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import yaml

from .exceptions import PolicyChangedError, PolicyLoadError


class Policy:
    """An immutable snapshot of one agent's allowed tools."""

    def __init__(self, agent_id: str, allowed_tools: frozenset[str], source_path: Path) -> None:
        self.agent_id = agent_id
        self.allowed_tools = allowed_tools
        self.source_path = source_path
        self._hash = _file_hash(source_path)

    def check_changed(self) -> None:
        """
        Verify the backing file hasn't changed since load.

        Raises PolicyChangedError if the file changed (operational safety —
        catches accidental mid-run human edits).
        """
        current = _file_hash(self.source_path)
        if current != self._hash:
            raise PolicyChangedError(self.agent_id)


class PolicyEngine(ABC):
    """
    Abstract base for policy enforcement.

    Approach A: YamlPolicyEngine (this file) — YAML files per agent.
    Approach B: PolicyBrokerEngine (future) — remote sidecar service.

    Both implement the same interface so callers are swappable.
    """

    @abstractmethod
    def load(self, policy_dir: str | Path) -> None:
        """Load all policies from the given directory."""

    @abstractmethod
    def is_allowed(self, agent_id: str, tool_name: str) -> bool:
        """
        Return True if agent_id may call tool_name.

        Also performs the operational safety hash check on every call.
        Raises PolicyChangedError if the policy file changed on disk.
        Raises PolicyLoadError if agent_id has no loaded policy.
        """

    @abstractmethod
    def get_policy_hash(self, agent_id: str) -> str:
        """
        Return the SHA-256 hash of the policy file for agent_id.

        Used by callers to record the policy version in audit log entries.
        Returns empty string if no policy is loaded for this agent.
        """

    @abstractmethod
    def agent_ids(self) -> list[str]:
        """Return all loaded agent IDs."""


class YamlPolicyEngine(PolicyEngine):
    """
    Policy engine backed by YAML files on disk.

    One file per agent: policies/<agent_id>.yaml

    Policy file format:
        agent_id: <id>          # must match filename (without .yaml)
        allowed_tools:
          - tool_name_1
          - tool_name_2

    Thread safety: policies dict is populated at load time and never mutated
    after that. Python's GIL makes dict reads thread-safe for concurrent agents.
    """

    def __init__(self) -> None:
        self._policies: dict[str, Policy] = {}
        self._lock = threading.RLock()

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    def load(self, policy_dir: str | Path) -> None:
        """
        Load all *.yaml files from policy_dir.

        Validates each file. Raises PolicyLoadError on the first invalid file.
        Raises PolicyLoadError if two files declare the same agent_id.
        """
        policy_dir = Path(policy_dir)
        if not policy_dir.is_dir():
            raise PolicyLoadError(f"Policy directory not found: {policy_dir}")

        yaml_files = sorted(policy_dir.glob("*.yaml"))
        if not yaml_files:
            raise PolicyLoadError(f"No policy files found in {policy_dir}")

        loaded: dict[str, Policy] = {}
        for path in yaml_files:
            policy = self._load_one(path)
            if policy.agent_id in loaded:
                raise PolicyLoadError(
                    f"Duplicate agent_id '{policy.agent_id}' in "
                    f"{path} and {loaded[policy.agent_id].source_path}"
                )
            loaded[policy.agent_id] = policy

        with self._lock:
            self._policies = loaded

    def _load_one(self, path: Path) -> Policy:
        """Parse and validate a single policy YAML file."""
        try:
            raw = path.read_text(encoding="utf-8")
        except OSError as e:
            raise PolicyLoadError(f"Cannot read {path}: {e}") from e

        try:
            data: Any = yaml.safe_load(raw)
        except yaml.YAMLError as e:
            raise PolicyLoadError(f"Invalid YAML in {path}: {e}") from e

        if not isinstance(data, dict):
            raise PolicyLoadError(f"{path}: expected a YAML mapping, got {type(data).__name__}")

        # agent_id validation
        agent_id = data.get("agent_id")
        if not agent_id or not isinstance(agent_id, str):
            raise PolicyLoadError(f"{path}: missing or invalid 'agent_id' field")

        expected_id = path.stem  # filename without .yaml
        if agent_id != expected_id:
            raise PolicyLoadError(
                f"{path}: agent_id '{agent_id}' does not match filename '{expected_id}.yaml'. "
                f"Rename the file or fix the agent_id field."
            )

        # allowed_tools validation
        allowed_tools = data.get("allowed_tools")
        if not allowed_tools:
            raise PolicyLoadError(
                f"{path}: 'allowed_tools' is missing or empty. "
                f"An agent with no allowed tools can do nothing. "
                f"Add at least one tool or remove this policy file."
            )
        if not isinstance(allowed_tools, list):
            raise PolicyLoadError(
                f"{path}: 'allowed_tools' must be a list, got {type(allowed_tools).__name__}"
            )
        if not all(isinstance(t, str) for t in allowed_tools):
            raise PolicyLoadError(f"{path}: all items in 'allowed_tools' must be strings")

        return Policy(
            agent_id=agent_id,
            allowed_tools=frozenset(allowed_tools),
            source_path=path,
        )

    # ------------------------------------------------------------------
    # Enforcement
    # ------------------------------------------------------------------

    def is_allowed(self, agent_id: str, tool_name: str) -> bool:
        """
        Return True if agent_id may call tool_name.

        Performs hash check on every call to detect mid-run policy changes.
        The entire read-validate-check sequence is held under the lock so
        a concurrent load() cannot swap the policy mid-check.
        """
        if not tool_name:
            return False

        with self._lock:
            policy = self._policies.get(agent_id)

            if policy is None:
                raise PolicyLoadError(
                    f"No policy loaded for agent '{agent_id}'. "
                    f"Create policies/{agent_id}.yaml and call load() first."
                )

            # Operational safety: catch accidental mid-run file edits.
            # Done inside the lock so concurrent load() cannot race us.
            policy.check_changed()

            return tool_name in policy.allowed_tools

    def get_policy_hash(self, agent_id: str) -> str:
        """
        Return the SHA-256 hash of the policy file for agent_id.

        Used by callers to record the policy version in audit log entries.
        Returns empty string if no policy is loaded for this agent.
        Thread-safe: holds the lock during the read.
        """
        with self._lock:
            policy = self._policies.get(agent_id)
            return policy._hash if policy else ""

    def agent_ids(self) -> list[str]:
        with self._lock:
            return list(self._policies.keys())


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

_MISSING_FILE_SENTINEL = "MISSING"


def _file_hash(path: Path) -> str:
    """
    SHA-256 of a file's contents.

    Returns the sentinel ``_MISSING_FILE_SENTINEL`` if the file cannot be read
    (missing, permission error, etc.).  Using a distinct sentinel instead of
    ``""`` means check_changed() will correctly detect the "file was deleted
    after load" case: the stored hash is a real SHA-256, the current hash is
    the sentinel, they differ, and PolicyChangedError is raised.

    It also prevents two independently missing files from comparing equal
    and silently passing the change check.
    """
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return _MISSING_FILE_SENTINEL
