FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/root/.cache/huggingface \
    WYOMING_AUDIO_DIR=/data/audio \
    WYOMING_DB_PATH=/data/history.db

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 libgl1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY . .
RUN pip install --no-cache-dir .

EXPOSE 10300 8080
VOLUME /data
ENTRYPOINT ["wyoming-cohere-transcribe"]
CMD ["--uri", "tcp://0.0.0.0:10300", "--device", "auto"]
