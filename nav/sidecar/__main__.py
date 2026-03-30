"""Entry point for `python -m nav.sidecar` and the `nav-sidecar` CLI."""

from __future__ import annotations

import sys


def main() -> None:
    try:
        import uvicorn
    except ImportError:
        print(
            "nav-sidecar requires uvicorn. Install with:\n"
            "  pip install 'agent-navigations[sidecar]'",
            file=sys.stderr,
        )
        sys.exit(1)

    from nav.sidecar.app import create_app
    from nav.sidecar.config import SidecarConfig

    cfg = SidecarConfig()
    app = create_app(cfg)

    print(
        f"nav-sidecar starting on {cfg.host}:{cfg.port}\n"
        f"  policy dir : {cfg.policy_dir}\n"
        f"  upstream   : OpenAI={cfg.upstream_openai}  Anthropic={cfg.upstream_anthropic}\n"
        f"  agent_id   : {cfg.agent_id or '(from X-Nav-Agent-Id header)'}\n"
        f"  log_dir    : {cfg.log_dir or '(stdout)'}\n"
        f"  reactive   : {cfg.enforce_reactive}"
    )

    uvicorn.run(app, host=cfg.host, port=cfg.port)


if __name__ == "__main__":
    main()
