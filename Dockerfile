FROM node:22-bookworm-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends python3 python3-venv stockfish ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Build the Fenshot adapter and install its platform-specific Node dependencies
# inside the image, so this also works on the VPS's ARM64 architecture.
COPY package.json package-lock.json ./
COPY vision/ ./vision/
COPY recognize_board.mjs ./
RUN npm ci && npm prune --omit=dev

COPY requirements.txt ./
RUN python3 -m venv /opt/venv \
    && /opt/venv/bin/pip install --no-cache-dir -r requirements.txt

COPY bot/ ./bot/
COPY run.py ./
RUN mkdir -p /app/data && chown -R node:node /app

ENV PATH="/opt/venv/bin:${PATH}" \
    STOCKFISH_PATH=/usr/games/stockfish \
    DATABASE_PATH=/app/data/bot.db

USER node
CMD ["python", "run.py"]
