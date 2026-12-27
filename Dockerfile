# The recipe for the app image. Docker saves each step, so the slow ones
# (packages, search model) run again only when something they need changes.
FROM python:3.14-slim

# uv installs our packages (like npm). We copy it from its official image.
COPY --from=ghcr.io/astral-sh/uv:0.13 /uv /bin/uv

WORKDIR /app

# 1. Packages. --locked = exactly the versions in uv.lock, like "npm ci".
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONPATH="/app/src" \
    PYTHONUNBUFFERED=1 \
    FASTEMBED_CACHE_PATH="/opt/models"

# 2. The search model goes into the image, so a start never has to download it.
COPY src/citewise/embedding/embedder.py /tmp/embedder.py
RUN python -c "import sys; sys.path.insert(0, '/tmp'); import embedder; embedder.get_model()"

# 3. Our code last, because it changes most often.
COPY src ./src

# Don't run as the all-powerful root user.
RUN useradd --create-home app
USER app

EXPOSE 8000
CMD ["uvicorn", "citewise.main:app", "--host", "0.0.0.0", "--port", "8000"]
