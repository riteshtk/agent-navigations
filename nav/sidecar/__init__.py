"""nav.sidecar — framework-agnostic HTTP proxy for policy enforcement.

Intercepts OpenAI and Anthropic API calls at the HTTP level.
Zero code changes required on the customer side.
"""

from nav.sidecar.app import create_app
from nav.sidecar.config import SidecarConfig

__all__ = ["create_app", "SidecarConfig"]
