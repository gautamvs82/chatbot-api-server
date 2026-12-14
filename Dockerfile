# The chatbot API server. Build: docker build -t chatbot-api .
FROM ghcr.io/astral-sh/uv:0.13.7 AS uv

FROM python:3.12-slim-trixie AS build
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app
# The dependencies first, so changing the code doesn't reinstall them
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project
COPY README.md ./
COPY src ./src
RUN uv sync --locked --no-dev --no-editable

FROM python:3.12-slim-trixie
RUN useradd --system --uid 10001 --no-create-home chatbot
WORKDIR /app
COPY --from=build /app/.venv /app/.venv
# The server reads its prompt from resources/ in the current directory
COPY resources ./resources
ENV PATH=/app/.venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    # Server processes in this container. Uvicorn reads it as the default for --workers.
    WEB_CONCURRENCY=2
USER chatbot
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=5s --start-period=20s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/readyz', timeout=4)"]
# --proxy-headers takes the client's address from the load balancer's X-Forwarded-For header
CMD ["uvicorn", "chatbot.main:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers", \
     "--forwarded-allow-ips", "*", "--timeout-graceful-shutdown", "30"]
