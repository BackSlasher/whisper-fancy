#!/usr/bin/env python3
"""
whisper-fancy web UI: Upload audio files and get streaming transcription.
"""

import asyncio
import json
import tempfile
import uuid
from pathlib import Path
from typing import AsyncGenerator

import click
import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import HTMLResponse, StreamingResponse

app = FastAPI(title="whisper-fancy")

# Store jobs in memory (for simplicity)
jobs: dict[str, dict] = {}


def load_audio(file_path: str, sample_rate: int = 16000) -> np.ndarray:
    """Load audio file and convert to mono float32 at target sample rate."""
    import librosa
    audio, _ = librosa.load(file_path, sr=sample_rate, mono=True)
    return audio


async def transcribe_streaming(
    audio: np.ndarray,
    model_size: str = "base",
    language: str | None = None,
) -> AsyncGenerator[dict, None]:
    """Transcribe audio and yield segments as SSE events."""
    from faster_whisper import WhisperModel

    device = "cuda" if torch.cuda.is_available() else "cpu"
    compute_type = "float16" if device == "cuda" else "int8"

    yield {"type": "status", "message": f"Loading Whisper model '{model_size}' on {device}..."}
    await asyncio.sleep(0)  # yield control

    model = WhisperModel(model_size, device=device, compute_type=compute_type)

    yield {"type": "status", "message": "Transcribing..."}
    await asyncio.sleep(0)

    segments, info = model.transcribe(
        audio,
        language=language if language else None,
        beam_size=5,
        word_timestamps=True,
        vad_filter=True,
    )

    detected_lang = info.language
    yield {
        "type": "language",
        "language": detected_lang,
        "probability": info.language_probability,
    }
    await asyncio.sleep(0)

    all_segments = []
    for segment in segments:
        seg_data = {
            "type": "segment",
            "start": segment.start,
            "end": segment.end,
            "text": segment.text.strip(),
        }
        all_segments.append(seg_data)
        yield seg_data
        await asyncio.sleep(0)

    yield {"type": "transcription_done", "segment_count": len(all_segments), "_segments": all_segments}
    await asyncio.sleep(0)


async def run_diarization(
    audio: np.ndarray,
    segments: list[dict],
    num_speakers: int | None = None,
) -> AsyncGenerator[dict, None]:
    """Run speaker diarization and yield results."""
    from speechbrain.inference.speaker import EncoderClassifier
    from sklearn.cluster import AgglomerativeClustering, KMeans

    yield {"type": "status", "message": "Loading speaker embedding model..."}
    await asyncio.sleep(0)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    classifier = EncoderClassifier.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb",
        run_opts={"device": device},
    )

    yield {"type": "status", "message": "Extracting speaker embeddings..."}
    await asyncio.sleep(0)

    sample_rate = 16000
    embeddings = []
    for seg in segments:
        start_sample = int(seg["start"] * sample_rate)
        end_sample = int(seg["end"] * sample_rate)
        segment_audio = audio[start_sample:end_sample]

        if len(segment_audio) < sample_rate * 0.5:
            segment_audio = np.pad(
                segment_audio, (0, int(sample_rate * 0.5) - len(segment_audio))
            )

        waveform = torch.tensor(segment_audio).unsqueeze(0)
        embedding = classifier.encode_batch(waveform)
        embeddings.append(embedding.squeeze().cpu().numpy())

    yield {"type": "status", "message": "Clustering speakers..."}
    await asyncio.sleep(0)

    if len(embeddings) == 0:
        speaker_labels = []
    elif len(embeddings) == 1:
        speaker_labels = [0]
    else:
        X = np.vstack(embeddings)
        if num_speakers is not None:
            clustering = KMeans(n_clusters=num_speakers, random_state=42, n_init=10)
        else:
            clustering = AgglomerativeClustering(
                n_clusters=None,
                distance_threshold=0.7,
                metric="cosine",
                linkage="average",
            )
        speaker_labels = clustering.fit_predict(X).tolist()

    # Yield final segments with speakers
    for seg, speaker in zip(segments, speaker_labels):
        seg["speaker"] = speaker
        yield {"type": "final_segment", **seg}
        await asyncio.sleep(0)

    num_detected = len(set(speaker_labels)) if speaker_labels else 0
    yield {"type": "done", "num_speakers": num_detected}


async def process_audio(
    file_path: str,
    model_size: str,
    language: str | None,
    num_speakers: int | None,
    diarize: bool,
) -> AsyncGenerator[str, None]:
    """Process audio file and yield SSE events."""
    try:
        yield f"data: {json.dumps({'type': 'status', 'message': 'Loading audio...'})}\n\n"

        audio = load_audio(file_path)
        duration = len(audio) / 16000
        yield f"data: {json.dumps({'type': 'info', 'duration': duration})}\n\n"

        # Pass 1: Transcription
        segments = []
        async for event in transcribe_streaming(audio, model_size, language):
            if event.get("type") == "segment":
                segments.append(event)
            # Extract segments from transcription_done event
            if "_segments" in event:
                segments = event.pop("_segments")
            yield f"data: {json.dumps(event)}\n\n"

        if not diarize:
            yield f"data: {json.dumps({'type': 'done', 'num_speakers': 0})}\n\n"
            return

        # Pass 2: Diarization
        yield f"data: {json.dumps({'type': 'status', 'message': 'Starting speaker diarization...'})}\n\n"
        async for event in run_diarization(audio, segments, num_speakers):
            yield f"data: {json.dumps(event)}\n\n"

    except Exception as e:
        yield f"data: {json.dumps({'type': 'error', 'message': str(e)})}\n\n"


@app.post("/transcribe")
async def transcribe(
    file: UploadFile = File(...),
    model: str = Form("base"),
    language: str = Form(""),
    num_speakers: int | None = Form(None),
    diarize: bool = Form(True),
):
    """Upload audio and get streaming transcription."""
    # Save uploaded file
    suffix = Path(file.filename).suffix if file.filename else ".wav"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = tmp.name

    lang = language if language else None

    return StreamingResponse(
        process_audio(tmp_path, model, lang, num_speakers, diarize),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/", response_class=HTMLResponse)
async def index():
    """Serve the web UI."""
    return HTML_PAGE


HTML_PAGE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>whisper-fancy</title>
    <style>
        * { box-sizing: border-box; }
        body {
            font-family: system-ui, -apple-system, sans-serif;
            max-width: 900px;
            margin: 0 auto;
            padding: 2rem;
            background: #0a0a0a;
            color: #e0e0e0;
        }
        h1 { color: #fff; margin-bottom: 0.5rem; }
        .subtitle { color: #888; margin-bottom: 2rem; }
        .upload-area {
            border: 2px dashed #333;
            border-radius: 12px;
            padding: 3rem;
            text-align: center;
            margin-bottom: 1.5rem;
            transition: border-color 0.2s, background 0.2s;
            cursor: pointer;
        }
        .upload-area:hover, .upload-area.dragover {
            border-color: #666;
            background: #111;
        }
        .upload-area.has-file {
            border-color: #4a9eff;
            background: #0d1a2d;
        }
        .file-name { color: #4a9eff; font-weight: 500; margin-top: 0.5rem; }
        .options {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 1rem;
            margin-bottom: 1.5rem;
        }
        .option { display: flex; flex-direction: column; gap: 0.5rem; }
        label { color: #888; font-size: 0.875rem; }
        select, input[type="number"] {
            background: #1a1a1a;
            border: 1px solid #333;
            color: #e0e0e0;
            padding: 0.75rem;
            border-radius: 8px;
            font-size: 1rem;
        }
        .checkbox-option {
            flex-direction: row;
            align-items: center;
            gap: 0.75rem;
        }
        .checkbox-option input { width: 1.25rem; height: 1.25rem; }
        button {
            background: #4a9eff;
            color: #000;
            border: none;
            padding: 1rem 2rem;
            border-radius: 8px;
            font-size: 1rem;
            font-weight: 600;
            cursor: pointer;
            width: 100%;
            transition: background 0.2s;
        }
        button:hover { background: #6ab0ff; }
        button:disabled { background: #333; color: #666; cursor: not-allowed; }
        .results {
            margin-top: 2rem;
            border: 1px solid #222;
            border-radius: 12px;
            overflow: hidden;
        }
        .status {
            padding: 1rem;
            background: #111;
            border-bottom: 1px solid #222;
            font-size: 0.875rem;
            color: #888;
        }
        .status.active { color: #4a9eff; }
        .transcript {
            padding: 1rem;
            max-height: 500px;
            overflow-y: auto;
        }
        .segment {
            padding: 0.75rem;
            border-radius: 8px;
            margin-bottom: 0.5rem;
            background: #111;
        }
        .segment.final { background: #0d1a2d; border-left: 3px solid #4a9eff; }
        .segment-time {
            font-size: 0.75rem;
            color: #666;
            font-family: monospace;
        }
        .segment-speaker {
            font-size: 0.75rem;
            color: #4a9eff;
            font-weight: 600;
            margin-left: 0.5rem;
        }
        .segment-text { margin-top: 0.25rem; }
        .hidden { display: none; }
        input[type="file"] { display: none; }
    </style>
</head>
<body>
    <h1>whisper-fancy</h1>
    <p class="subtitle">Transcribe audio with speaker diarization</p>

    <form id="form">
        <div class="upload-area" id="dropZone">
            <div>Drop audio file here or click to select</div>
            <div class="file-name hidden" id="fileName"></div>
            <input type="file" id="fileInput" accept="audio/*,.mp3,.wav,.m4a,.ogg,.flac">
        </div>

        <div class="options">
            <div class="option">
                <label for="model">Model</label>
                <select id="model" name="model">
                    <option value="tiny">tiny (fast)</option>
                    <option value="base" selected>base (balanced)</option>
                    <option value="small">small</option>
                    <option value="medium">medium</option>
                    <option value="large-v3">large-v3 (best)</option>
                </select>
            </div>
            <div class="option">
                <label for="language">Language (empty = auto)</label>
                <select id="language" name="language">
                    <option value="">Auto-detect</option>
                    <option value="en">English</option>
                    <option value="es">Spanish</option>
                    <option value="fr">French</option>
                    <option value="de">German</option>
                    <option value="it">Italian</option>
                    <option value="pt">Portuguese</option>
                    <option value="nl">Dutch</option>
                    <option value="pl">Polish</option>
                    <option value="ru">Russian</option>
                    <option value="zh">Chinese</option>
                    <option value="ja">Japanese</option>
                    <option value="ko">Korean</option>
                    <option value="ar">Arabic</option>
                    <option value="he">Hebrew</option>
                </select>
            </div>
            <div class="option">
                <label for="numSpeakers">Speakers (empty = auto)</label>
                <input type="number" id="numSpeakers" name="num_speakers" min="1" max="20" placeholder="Auto">
            </div>
            <div class="option checkbox-option">
                <input type="checkbox" id="diarize" name="diarize" checked>
                <label for="diarize">Speaker diarization</label>
            </div>
        </div>

        <button type="submit" id="submitBtn" disabled>Select a file first</button>
    </form>

    <div class="results hidden" id="results">
        <div class="status" id="status">Ready</div>
        <div class="transcript" id="transcript"></div>
    </div>

    <script>
        const form = document.getElementById('form');
        const fileInput = document.getElementById('fileInput');
        const dropZone = document.getElementById('dropZone');
        const fileName = document.getElementById('fileName');
        const submitBtn = document.getElementById('submitBtn');
        const results = document.getElementById('results');
        const status = document.getElementById('status');
        const transcript = document.getElementById('transcript');

        let selectedFile = null;

        function formatTime(seconds) {
            const h = Math.floor(seconds / 3600);
            const m = Math.floor((seconds % 3600) / 60);
            const s = (seconds % 60).toFixed(1);
            return h > 0 ? `${h}:${m.toString().padStart(2,'0')}:${s.padStart(4,'0')}`
                         : `${m}:${s.padStart(4,'0')}`;
        }

        function handleFile(file) {
            if (!file) return;
            selectedFile = file;
            fileName.textContent = file.name;
            fileName.classList.remove('hidden');
            dropZone.classList.add('has-file');
            submitBtn.disabled = false;
            submitBtn.textContent = 'Transcribe';
        }

        dropZone.addEventListener('click', () => fileInput.click());
        fileInput.addEventListener('change', (e) => handleFile(e.target.files[0]));

        dropZone.addEventListener('dragover', (e) => {
            e.preventDefault();
            dropZone.classList.add('dragover');
        });
        dropZone.addEventListener('dragleave', () => dropZone.classList.remove('dragover'));
        dropZone.addEventListener('drop', (e) => {
            e.preventDefault();
            dropZone.classList.remove('dragover');
            handleFile(e.dataTransfer.files[0]);
        });

        form.addEventListener('submit', async (e) => {
            e.preventDefault();
            if (!selectedFile) return;

            results.classList.remove('hidden');
            transcript.innerHTML = '';
            status.textContent = 'Starting...';
            status.classList.add('active');
            submitBtn.disabled = true;
            submitBtn.textContent = 'Processing...';

            const formData = new FormData();
            formData.append('file', selectedFile);
            formData.append('model', document.getElementById('model').value);
            formData.append('language', document.getElementById('language').value);
            formData.append('diarize', document.getElementById('diarize').checked);
            const numSpeakers = document.getElementById('numSpeakers').value;
            if (numSpeakers) formData.append('num_speakers', numSpeakers);

            try {
                const response = await fetch('/transcribe', {
                    method: 'POST',
                    body: formData,
                });

                const reader = response.body.getReader();
                const decoder = new TextDecoder();
                let buffer = '';

                while (true) {
                    const { done, value } = await reader.read();
                    if (done) break;

                    buffer += decoder.decode(value, { stream: true });
                    const lines = buffer.split('\\n');
                    buffer = lines.pop() || '';

                    for (const line of lines) {
                        if (line.startsWith('data: ')) {
                            try {
                                const data = JSON.parse(line.slice(6));
                                handleEvent(data);
                            } catch {}
                        }
                    }
                }
            } catch (err) {
                status.textContent = 'Error: ' + err.message;
                status.classList.remove('active');
            }

            submitBtn.disabled = false;
            submitBtn.textContent = 'Transcribe';
        });

        function handleEvent(data) {
            switch (data.type) {
                case 'status':
                    status.textContent = data.message;
                    break;
                case 'info':
                    status.textContent = `Duration: ${formatTime(data.duration)}`;
                    break;
                case 'language':
                    const pct = (data.probability * 100).toFixed(1);
                    status.textContent = `Detected: ${data.language} (${pct}%)`;
                    break;
                case 'segment':
                    const seg = document.createElement('div');
                    seg.className = 'segment';
                    seg.innerHTML = `
                        <span class="segment-time">${formatTime(data.start)} - ${formatTime(data.end)}</span>
                        <div class="segment-text">${escapeHtml(data.text)}</div>
                    `;
                    transcript.appendChild(seg);
                    transcript.scrollTop = transcript.scrollHeight;
                    break;
                case 'final_segment':
                    const finalSeg = document.createElement('div');
                    finalSeg.className = 'segment final';
                    finalSeg.innerHTML = `
                        <span class="segment-time">${formatTime(data.start)} - ${formatTime(data.end)}</span>
                        <span class="segment-speaker">SPEAKER_${data.speaker}</span>
                        <div class="segment-text">${escapeHtml(data.text)}</div>
                    `;
                    transcript.appendChild(finalSeg);
                    transcript.scrollTop = transcript.scrollHeight;
                    break;
                case 'transcription_done':
                    status.textContent = `Transcribed ${data.segment_count} segments. Running diarization...`;
                    break;
                case 'done':
                    status.textContent = `Done! Detected ${data.num_speakers} speaker(s)`;
                    status.classList.remove('active');
                    break;
                case 'error':
                    status.textContent = 'Error: ' + data.message;
                    status.classList.remove('active');
                    break;
            }
        }

        function escapeHtml(text) {
            const div = document.createElement('div');
            div.textContent = text;
            return div.innerHTML;
        }
    </script>
</body>
</html>
"""


def main():
    """Run the web server."""
    import click

    @click.command()
    @click.option("--host", default="0.0.0.0", help="Host to bind to")
    @click.option("--port", default=8000, help="Port to bind to")
    def run(host: str, port: int):
        """Start the whisper-fancy web UI."""
        click.echo(f"Starting whisper-fancy web UI at http://{host}:{port}")
        uvicorn.run(app, host=host, port=port)

    run()


if __name__ == "__main__":
    main()
