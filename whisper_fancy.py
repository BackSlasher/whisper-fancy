#!/usr/bin/env python3
"""
whisper-fancy: Transcribe audio with speaker diarization.

Two-pass approach:
1. Stream transcription segments as they're processed
2. Run speaker diarization and output final attributed transcript
"""

import json
import sys
from pathlib import Path
from typing import Iterator

import click
import numpy as np
import torch
from rich.console import Console

console = Console(stderr=True)


def load_audio(file_path: str, sample_rate: int = 16000) -> np.ndarray:
    """Load audio file and convert to mono float32 at target sample rate."""
    import librosa

    # librosa handles mono conversion and resampling
    audio, _ = librosa.load(file_path, sr=sample_rate, mono=True)
    return audio


def transcribe_streaming(
    audio: np.ndarray,
    model_size: str = "base",
    language: str | None = None,
    device: str = "auto",
) -> Iterator[dict]:
    """
    Transcribe audio and yield segments as they're processed.

    Yields dicts with: start, end, text, language
    """
    from faster_whisper import WhisperModel

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    compute_type = "float16" if device == "cuda" else "int8"

    console.print(f"[dim]Loading Whisper model '{model_size}' on {device}...[/dim]")
    model = WhisperModel(model_size, device=device, compute_type=compute_type)

    console.print("[dim]Transcribing...[/dim]")
    segments, info = model.transcribe(
        audio,
        language=language,
        beam_size=5,
        word_timestamps=True,
        vad_filter=True,
    )

    if language is None:
        console.print(
            f"[dim]Detected language: {info.language} ({info.language_probability:.1%})[/dim]"
        )

    for segment in segments:
        yield {
            "start": segment.start,
            "end": segment.end,
            "text": segment.text.strip(),
            "language": info.language,
            "words": [
                {"start": w.start, "end": w.end, "word": w.word}
                for w in (segment.words or [])
            ],
        }


def extract_speaker_embeddings(
    audio: np.ndarray,
    segments: list[dict],
    sample_rate: int = 16000,
) -> list[np.ndarray]:
    """Extract speaker embeddings for each segment using SpeechBrain."""
    from speechbrain.inference.speaker import EncoderClassifier

    console.print("[dim]Loading speaker embedding model...[/dim]")
    classifier = EncoderClassifier.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb",
        run_opts={"device": "cuda" if torch.cuda.is_available() else "cpu"},
    )

    embeddings = []
    for seg in segments:
        start_sample = int(seg["start"] * sample_rate)
        end_sample = int(seg["end"] * sample_rate)
        segment_audio = audio[start_sample:end_sample]

        if len(segment_audio) < sample_rate * 0.5:  # less than 0.5s
            # Pad short segments
            segment_audio = np.pad(
                segment_audio, (0, int(sample_rate * 0.5) - len(segment_audio))
            )

        waveform = torch.tensor(segment_audio).unsqueeze(0)
        embedding = classifier.encode_batch(waveform)
        embeddings.append(embedding.squeeze().cpu().numpy())

    return embeddings


def cluster_speakers(
    embeddings: list[np.ndarray], num_speakers: int | None = None
) -> list[int]:
    """Cluster embeddings to identify speakers."""
    from sklearn.cluster import AgglomerativeClustering, KMeans

    if len(embeddings) == 0:
        return []

    if len(embeddings) == 1:
        return [0]

    X = np.vstack(embeddings)

    if num_speakers is not None:
        clustering = KMeans(n_clusters=num_speakers, random_state=42, n_init=10)
    else:
        clustering = AgglomerativeClustering(
            n_clusters=None,
            distance_threshold=0.7,  # tuned for ECAPA embeddings
            metric="cosine",
            linkage="average",
        )

    labels = clustering.fit_predict(X)
    return labels.tolist()


def format_timestamp(seconds: float) -> str:
    """Format seconds as HH:MM:SS.mmm"""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = seconds % 60
    return f"{hours:02d}:{minutes:02d}:{secs:06.3f}"


def format_srt_timestamp(seconds: float) -> str:
    """Format seconds as SRT timestamp (HH:MM:SS,mmm)"""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int((seconds % 1) * 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def output_streaming(segment: dict, fmt: str, index: int):
    """Output a single segment in streaming mode."""
    if fmt == "jsonl":
        print(json.dumps(segment), flush=True)
    elif fmt == "text":
        print(
            f"[{format_timestamp(segment['start'])} -> {format_timestamp(segment['end'])}] {segment['text']}",
            flush=True,
        )
    elif fmt == "srt":
        print(f"{index}", flush=True)
        print(
            f"{format_srt_timestamp(segment['start'])} --> {format_srt_timestamp(segment['end'])}",
            flush=True,
        )
        print(segment["text"], flush=True)
        print(flush=True)


def output_final(segments: list[dict], fmt: str, output_path: str | None):
    """Output final transcript with speaker attribution."""
    output = sys.stdout if output_path is None else open(output_path, "w")

    try:
        if fmt == "json":
            json.dump({"segments": segments}, output, indent=2)
            output.write("\n")
        elif fmt == "jsonl":
            for seg in segments:
                json.dump(seg, output)
                output.write("\n")
        elif fmt == "text":
            for seg in segments:
                speaker = seg.get("speaker", "?")
                print(
                    f"[{format_timestamp(seg['start'])} -> {format_timestamp(seg['end'])}] "
                    f"SPEAKER_{speaker}: {seg['text']}",
                    file=output,
                )
        elif fmt == "srt":
            for i, seg in enumerate(segments, 1):
                speaker = seg.get("speaker", "?")
                print(f"{i}", file=output)
                print(
                    f"{format_srt_timestamp(seg['start'])} --> {format_srt_timestamp(seg['end'])}",
                    file=output,
                )
                print(f"[SPEAKER_{speaker}] {seg['text']}", file=output)
                print(file=output)
    finally:
        if output_path is not None:
            output.close()


@click.command()
@click.argument("input_file", type=click.Path(exists=True))
@click.option(
    "-o", "--output", "output_path", type=click.Path(), help="Output file (default: stdout)"
)
@click.option(
    "-f",
    "--format",
    "output_format",
    type=click.Choice(["json", "jsonl", "text", "srt"]),
    default="text",
    help="Output format",
)
@click.option(
    "-m",
    "--model",
    "model_size",
    default="base",
    help="Whisper model size (tiny, base, small, medium, large-v3)",
)
@click.option(
    "-l",
    "--language",
    default=None,
    help="Language code (e.g., en, es) or leave empty for auto-detect",
)
@click.option(
    "-s",
    "--num-speakers",
    type=int,
    default=None,
    help="Number of speakers (auto-detect if not specified)",
)
@click.option(
    "--stream/--no-stream", default=True, help="Stream transcription output (default: on)"
)
@click.option(
    "--device",
    type=click.Choice(["auto", "cpu", "cuda"]),
    default="auto",
    help="Compute device",
)
@click.option("--no-diarize", is_flag=True, help="Skip speaker diarization")
def main(
    input_file: str,
    output_path: str | None,
    output_format: str,
    model_size: str,
    language: str | None,
    num_speakers: int | None,
    stream: bool,
    device: str,
    no_diarize: bool,
):
    """
    Transcribe audio with speaker diarization.

    Two-pass approach: streams transcription first, then adds speaker labels.
    """
    console.print(f"[bold]whisper-fancy[/bold] - Transcribing {input_file}")

    # Load audio
    with console.status("[bold green]Loading audio..."):
        audio = load_audio(input_file)
        duration = len(audio) / 16000
        console.print(f"[dim]Audio duration: {format_timestamp(duration)}[/dim]")

    # Pass 1: Transcription (streaming)
    segments = []
    for i, segment in enumerate(
        transcribe_streaming(audio, model_size, language, device), 1
    ):
        segments.append(segment)
        if stream:
            output_streaming(segment, output_format, i)

    if no_diarize:
        if not stream:
            output_final(segments, output_format, output_path)
        return

    # Pass 2: Speaker diarization
    if stream:
        console.print("\n[bold]--- Pass 2: Speaker Diarization ---[/bold]")

    with console.status("[bold green]Extracting speaker embeddings..."):
        embeddings = extract_speaker_embeddings(audio, segments)

    with console.status("[bold green]Clustering speakers..."):
        speaker_labels = cluster_speakers(embeddings, num_speakers)

    # Merge speaker labels into segments
    for seg, speaker in zip(segments, speaker_labels):
        seg["speaker"] = speaker

    num_detected = len(set(speaker_labels)) if speaker_labels else 0
    console.print(f"[dim]Detected {num_detected} speaker(s)[/dim]")

    # Output final result
    if stream:
        console.print("\n[bold]--- Final Transcript with Speakers ---[/bold]")

    output_final(segments, output_format, output_path)


if __name__ == "__main__":
    main()
