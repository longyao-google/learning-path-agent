# Stage 1: Build React + Vite frontend
FROM node:22-slim AS web-builder
WORKDIR /web
COPY frontend/package.json frontend/package-lock.json* ./
RUN npm install --no-audit --no-fund
COPY frontend/index.html frontend/vite.config.js ./
COPY frontend/src ./src
RUN npm run build

# Stage 2: Python FastAPI serving API bridge + static UI
FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.7.12 /uv /uvx /bin/

WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
COPY app ./app
COPY frontend/api.py ./frontend/api.py
RUN touch ./frontend/__init__.py
COPY --from=web-builder /web/dist ./frontend/dist

RUN uv sync --frozen --no-dev

ENV PATH="/app/.venv/bin:$PATH"
ENV PORT=8080
ENV GOOGLE_GENAI_USE_ENTERPRISE=true
ENV GOOGLE_CLOUD_LOCATION=global

EXPOSE 8080
CMD ["uvicorn", "frontend.api:api", "--host", "0.0.0.0", "--port", "8080"]
