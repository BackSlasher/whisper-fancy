# whisper-fancy

Transcribe audio files with speaker diarization (who said what).

## Features

- **Two-pass transcription**: Streams transcript immediately, then adds speaker labels
- **Speaker diarization**: Attributes speech to individual speakers using SpeechBrain
- **Multi-language**: Auto-detects language, handles code-switching
- **Multiple output formats**: Plain text, JSON, JSONL, SRT subtitles
- **CPU & GPU support**: Works on CPU, faster with CUDA

## Quick Start

### Docker (recommended)

```bash
# Place audio files in ./data, then:
docker compose run --rm cli whisper-fancy /data/audio.mp3

# With GPU
docker compose run --rm cli-cuda whisper-fancy /data/audio.mp3

# Save output to file
docker compose run --rm cli whisper-fancy -o /data/audio.txt /data/audio.mp3
```

### Local

```bash
uv sync
uv run whisper-fancy audio.mp3
```

## Usage

```bash
# Basic transcription with speaker diarization
whisper-fancy recording.mp3

# Output to file as SRT subtitles
whisper-fancy recording.mp3 -o transcript.srt -f srt

# Use larger model for better accuracy
whisper-fancy recording.mp3 -m large-v3

# Skip diarization (transcription only)
whisper-fancy recording.mp3 --no-diarize

# Specify number of speakers
whisper-fancy recording.mp3 -s 3

# Force specific language
whisper-fancy recording.mp3 -l en
```

## Output Formats

| Format | Description |
|--------|-------------|
| `text` | Timestamped plain text with speaker labels (default) |
| `json` | Single JSON object with all segments |
| `jsonl` | One JSON object per line (streaming-friendly) |
| `srt`  | SRT subtitles with speaker labels |

## How It Works

1. **Pass 1 - Transcription**: Uses [faster-whisper](https://github.com/SYSTRAN/faster-whisper) to transcribe audio. Segments stream to stdout as they're processed.

2. **Pass 2 - Diarization**: Extracts speaker embeddings with [SpeechBrain](https://speechbrain.github.io/) (ECAPA-TDNN model), then clusters them to identify distinct speakers.

## TODO

- [ ] Test with real audio files
- [ ] Non-speech detection: quickly skip silence/music/noise segments before transcription
- [ ] Add progress bar for large files  
- [ ] Chunked processing for very large files (multi-hour)
- [ ] Option to name speakers (SPEAKER_0 -> "Alice")
- [ ] VTT output format
- [ ] Confidence scores in output
- [ ] Pre-download models in Docker build (optional flag)
- [ ] CI/CD and automated tests
- [ ] Publish to Docker Hub / ghcr.io

## Requirements

- Python 3.12+
- FFmpeg (for audio decoding)
- ~2GB disk for models (downloaded on first run)
- GPU optional but recommended for large files

## License

MIT
