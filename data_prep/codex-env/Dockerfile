FROM node:22-bookworm-slim
ARG DEBIAN_MIRROR=deb.debian.org
RUN sed -i "s@deb.debian.org/debian\$@${DEBIAN_MIRROR}/debian@g" /etc/apt/sources.list.d/debian.sources \
    && apt-get update && apt-get install -y --no-install-recommends python3 ca-certificates \
    && rm -rf /var/lib/apt/lists/* && npm install -g @openai/codex@0.166.0
ENV PYTHONDONTWRITEBYTECODE=1
WORKDIR /workspace
