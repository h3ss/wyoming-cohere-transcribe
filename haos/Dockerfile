FROM ghcr.io/home-assistant/base-debian:trixie

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates git libgl1 libgomp1 python3 python3-pip python3-venv \
    && rm -rf /var/lib/apt/lists/*

# The app folder is the Docker build context, so fetch the current source here.
RUN git clone --depth 1 https://github.com/h3ss/wyoming-cohere-transcribe.git /app \
    && python3 -m venv /venv \
    && /venv/bin/pip install --no-cache-dir /app

COPY run.sh /run.sh
RUN chmod a+x /run.sh

ENV PATH="/venv/bin:${PATH}" \
    HF_HOME=/data/huggingface \
    WYOMING_AUDIO_DIR=/data/audio \
    WYOMING_DB_PATH=/data/history.db

CMD ["/run.sh"]
