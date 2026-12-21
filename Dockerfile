FROM node:22-alpine AS ui-builder

WORKDIR /ui
COPY frontend/package*.json ./
RUN npm ci
COPY frontend/index.html frontend/tsconfig.json frontend/vite.config.ts ./
COPY frontend/src ./src
RUN npm run build

FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    libstdc++6 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system skycrew \
    && useradd --system --gid skycrew --home-dir /app --shell /sbin/nologin skycrew

COPY requirements-skycrew.txt .
RUN pip install --no-cache-dir -r requirements-skycrew.txt

COPY src/skycrew /app/src/skycrew
COPY scripts /app/scripts
COPY knowledge/sops /app/knowledge/sops
COPY --from=ui-builder /ui/dist /app/frontend/dist

RUN chown -R skycrew:skycrew /app

USER skycrew

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)" || exit 1

CMD ["uvicorn", "--factory", "skycrew.api:create_app", "--host", "0.0.0.0", "--port", "8000", "--timeout-keep-alive", "65"]
