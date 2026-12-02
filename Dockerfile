FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.12.18 /uv /bin/uv

RUN useradd -m -u 1000 user && mkdir -p /app/demo_data && chown -R user:user /app
WORKDIR /app
ENV HOME=/home/user \
    PATH="/app/.venv/bin:$PATH" \
    UV_LINK_MODE=copy \
    PUBLIC_DEMO_MODE=true \
    MINI_AGENT_DB_PATH=/tmp/mini_agent.db

COPY --chown=user:user pyproject.toml uv.lock README.md ./
COPY --chown=user:user src/ src/
COPY --chown=user:user demo_data/mini_agent_demo.db demo_data/mini_agent_demo.db

USER user
RUN uv sync --locked --no-dev
EXPOSE 7860
CMD ["sh", "-c", "exec uvicorn mini_agent.web.app:create_app --factory --host 0.0.0.0 --port \"${PORT:-7860}\""]
