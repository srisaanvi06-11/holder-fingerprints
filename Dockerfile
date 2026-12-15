FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

WORKDIR /app
COPY pyproject.toml uv.lock README.md LICENSE ./
COPY src ./src
COPY configs ./configs
COPY data/processed ./data/processed
RUN uv sync --locked --no-dev
# Rebuild the promoted exit-risk artifact from the committed panel (about a
# minute); the release workflow attaches the same artifact to each tag.
ARG MODEL_VERSION=1.0.0
RUN uv run dsm-project build-exit-artifact --version "${MODEL_VERSION}" --output artifacts/exit-risk/current

EXPOSE 8000
CMD ["uv", "run", "dsm-project", "serve", "--artifact", "artifacts/exit-risk/current", "--host", "0.0.0.0", "--port", "8000"]
