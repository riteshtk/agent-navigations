FROM python:3.12-slim

WORKDIR /app

# Copy package files first (layer cache: deps don't change with source edits)
COPY pyproject.toml .
COPY nav/ nav/
COPY policies/ policies/

# Install sidecar extras
RUN pip install --no-cache-dir ".[sidecar]"

# Policies directory (can be mounted over at runtime)
VOLUME ["/app/policies"]

# Default port
EXPOSE 8080

# Environment defaults (override at runtime)
ENV NAV_POLICY_DIR=/app/policies \
    NAV_HOST=0.0.0.0 \
    NAV_PORT=8080

CMD ["python", "-m", "nav.sidecar"]
