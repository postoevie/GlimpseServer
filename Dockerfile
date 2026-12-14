# syntax=docker/dockerfile:1
FROM python:3.12-slim

# uv is copied from its own image rather than pip-installed, so it never lands in the final layer
# and the build does not pay for bootstrapping a package manager.
COPY --from=ghcr.io/astral-sh/uv:0.11.7 /uv /uvx /bin/

# UV_COMPILE_BYTECODE: compile .pyc at install time instead of on first request.
# UV_LINK_MODE=copy: image layers are separate filesystems, so hardlinks between the uv cache and
#   the environment are impossible; copying is what uv recommends for containers.
# UV_PROJECT_ENVIRONMENT: install into the image's own interpreter, not a project-local .venv.
ENV PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/usr/local

WORKDIR /app

# Two-phase install, so a code change does not re-resolve or re-download dependencies:
#   1. dependencies only — needs pyproject.toml + uv.lock, not the source
#   2. the project itself — needs the source
# `--frozen` keeps both phases on the committed lock file, so a build never silently resolves
# different versions than CI or a developer's machine.
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-install-project --no-dev

COPY app ./app
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev

EXPOSE 8000

# The slim base image ships without curl/wget, so the probe uses only the standard library.
# urlopen() raises on a non-2xx response, which makes the check exit non-zero on failure.
# start-period covers uvicorn startup, so early failures do not count against the retries.
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
