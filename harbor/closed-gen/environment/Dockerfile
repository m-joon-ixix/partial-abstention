FROM node:22-bookworm-slim
RUN apt-get update && apt-get install -y --no-install-recommends python3 ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && npm install -g @openai/codex@0.166.0 @anthropic-ai/claude-code@2.1.322
ENV PYTHONDONTWRITEBYTECODE=1
WORKDIR /workspace
