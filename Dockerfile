FROM python:3.12-slim

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    git \
    && rm -rf /var/lib/apt/lists/*

# Install uv
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /app

# Copy project files
COPY pyproject.toml README.md whisper_fancy.py whisper_fancy_web.py ./

# Install dependencies
RUN uv sync --no-dev

# Pre-download models on build (optional, makes first run faster)
# Uncomment to bake models into image (increases image size significantly)
# RUN uv run python -c "from faster_whisper import WhisperModel; WhisperModel('base', device='cpu')"
# RUN uv run python -c "from speechbrain.inference.speaker import EncoderClassifier; EncoderClassifier.from_hparams(source='speechbrain/spkrec-ecapa-voxceleb')"

# Default to CLI mode - use --project so it works from any working directory
ENTRYPOINT ["uv", "run", "--project", "/app"]
CMD ["whisper-fancy", "--help"]
