#!/usr/bin/env python3
"""
Local audio transcription with speaker diarization.
Supports multi-channel audio with multiple speakers per channel.
Auto-detects best backend: MLX on Apple Silicon, CUDA/CPU elsewhere.
"""

import argparse
import json
import os
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from enum import Enum

from dotenv import load_dotenv
import torch

# Load .env file from current directory or project root
load_dotenv()

import whisperx
from pydub import AudioSegment
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.table import Table

console = Console()


class WhisperBackend(Enum):
    """Available Whisper backends."""
    MLX = "mlx"          # Apple Silicon GPU (fastest on M-series)
    WHISPERX = "whisperx"  # CUDA or CPU via faster-whisper


# MLX model mapping
MLX_MODELS = {
    "tiny": "mlx-community/whisper-tiny-mlx",
    "base": "mlx-community/whisper-base-mlx",
    "small": "mlx-community/whisper-small-mlx",
    "medium": "mlx-community/whisper-medium-mlx",
    "large-v2": "mlx-community/whisper-large-v2-mlx",
    "large-v3": "mlx-community/whisper-large-v3-mlx",
    "large-v3-turbo": "mlx-community/whisper-large-v3-turbo",
}

# WhisperX supported models
WHISPERX_MODELS = ["tiny", "base", "small", "medium", "large-v2", "large-v3"]


def detect_backend() -> WhisperBackend:
    """
    Detect the best available Whisper backend.

    Priority:
    1. MLX on Apple Silicon (fastest)
    2. WhisperX with CUDA
    3. WhisperX with CPU
    """
    # Check for MLX (Apple Silicon)
    try:
        import mlx.core as mx
        # Verify MLX is functional
        _ = mx.array([1.0])
        console.print("[dim]MLX detected - using Apple Silicon GPU[/dim]")
        return WhisperBackend.MLX
    except (ImportError, Exception):
        pass

    # Fall back to whisperx (CUDA or CPU)
    if torch.cuda.is_available():
        console.print("[dim]CUDA detected - using GPU acceleration[/dim]")
    else:
        console.print("[dim]Using CPU (no GPU acceleration available)[/dim]")

    return WhisperBackend.WHISPERX


def get_pytorch_device() -> str:
    """Detect the best available PyTorch device for pyannote/alignment."""
    if torch.cuda.is_available():
        return "cuda"
    elif torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def get_whisperx_device() -> tuple[str, str]:
    """Get device and compute type for whisperx."""
    if torch.cuda.is_available():
        return "cuda", "float16"
    return "cpu", "int8"


@dataclass
class Utterance:
    """A single utterance with speaker and timing info."""
    channel: int
    speaker: str
    start: float
    end: float
    text: str

    def to_dict(self) -> dict:
        return {
            "channel": self.channel,
            "speaker": self.speaker,
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "text": self.text,
        }


@dataclass
class TranscriptionResult:
    """Complete transcription result with all channels."""
    input_file: str
    num_channels: int
    language: str
    backend: str
    utterances: list[Utterance] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "input_file": self.input_file,
            "num_channels": self.num_channels,
            "language": self.language,
            "backend": self.backend,
            "utterances": [u.to_dict() for u in self.utterances],
        }


def extract_channels(audio_path: str) -> list[tuple[int, str]]:
    """
    Extract individual channels from audio file.
    Returns list of (channel_index, temp_file_path) tuples.
    """
    audio = AudioSegment.from_file(audio_path)
    num_channels = audio.channels

    if num_channels == 1:
        console.print(f"[dim]Audio is mono (1 channel)[/dim]")
        return [(0, audio_path)]

    console.print(f"[dim]Audio has {num_channels} channels, extracting...[/dim]")

    channels = audio.split_to_mono()
    temp_files = []

    for i, channel in enumerate(channels):
        temp_path = tempfile.mktemp(suffix=f"_channel_{i}.wav")
        channel.export(temp_path, format="wav")
        temp_files.append((i, temp_path))

    return temp_files


def transcribe_with_mlx(audio_path: str, model_size: str, language: str | None) -> tuple[list[dict], str]:
    """Transcribe using MLX Whisper (Apple Silicon GPU)."""
    import mlx_whisper

    mlx_model = MLX_MODELS.get(model_size)
    if not mlx_model:
        # Fall back to medium if model not available in MLX
        console.print(f"[yellow]Model {model_size} not available in MLX, using medium[/yellow]")
        mlx_model = MLX_MODELS["medium"]

    transcribe_options = {}
    if language:
        transcribe_options["language"] = language

    result = mlx_whisper.transcribe(
        audio_path,
        path_or_hf_repo=mlx_model,
        **transcribe_options,
    )

    segments = []
    for segment in result.get("segments", []):
        segments.append({
            "start": segment["start"],
            "end": segment["end"],
            "text": segment["text"],
        })

    return segments, result.get("language", "en")


def transcribe_with_whisperx(
    audio_path: str,
    model_size: str,
    language: str | None,
    whisperx_model,
) -> tuple[list[dict], str]:
    """Transcribe using WhisperX (CUDA or CPU)."""
    audio = whisperx.load_audio(audio_path)
    result = whisperx_model.transcribe(audio, batch_size=16)

    segments = []
    for segment in result.get("segments", []):
        segments.append({
            "start": segment["start"],
            "end": segment["end"],
            "text": segment["text"],
        })

    return segments, result.get("language", "en")


def process_channel(
    channel_idx: int,
    audio_path: str,
    backend: WhisperBackend,
    model_size: str,
    language: str | None,
    whisperx_model,  # Only used for WhisperBackend.WHISPERX
    diarize_model,
    align_model,
    align_metadata,
    pytorch_device: str,
    min_speakers: int | None,
    max_speakers: int | None,
) -> tuple[list[Utterance], str]:
    """Process a single channel: transcribe, align, and diarize."""

    # Step 1: Transcribe with appropriate backend
    if backend == WhisperBackend.MLX:
        segments, detected_language = transcribe_with_mlx(audio_path, model_size, language)
    else:
        segments, detected_language = transcribe_with_whisperx(
            audio_path, model_size, language, whisperx_model
        )

    # Step 2: Load audio for whisperx alignment and diarization
    audio = whisperx.load_audio(audio_path)

    # Step 3: Align with whisperx (uses wav2vec2)
    result = whisperx.align(
        segments,
        align_model,
        align_metadata,
        audio,
        pytorch_device,
        return_char_alignments=False,
    )

    # Step 4: Diarize with pyannote
    diarize_kwargs = {}
    if min_speakers is not None:
        diarize_kwargs["min_speakers"] = min_speakers
    if max_speakers is not None:
        diarize_kwargs["max_speakers"] = max_speakers

    diarize_segments = diarize_model(audio, **diarize_kwargs)

    # Step 5: Assign speakers to segments
    result = whisperx.assign_word_speakers(diarize_segments, result)

    # Convert to Utterance objects
    utterances = []
    for segment in result.get("segments", []):
        speaker = segment.get("speaker", "UNKNOWN")
        speaker_label = f"CH{channel_idx + 1}_{speaker}"

        utterances.append(Utterance(
            channel=channel_idx,
            speaker=speaker_label,
            start=segment["start"],
            end=segment["end"],
            text=segment["text"].strip(),
        ))

    return utterances, detected_language


def format_timestamp(seconds: float) -> str:
    """Convert seconds to SRT timestamp format."""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int((seconds % 1) * 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def format_timestamp_vtt(seconds: float) -> str:
    """Convert seconds to VTT timestamp format."""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int((seconds % 1) * 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{millis:03d}"


def write_output(result: TranscriptionResult, output_path: str, format: str):
    """Write transcription result to file in specified format."""

    sorted_utterances = sorted(result.utterances, key=lambda u: u.start)

    if format == "json":
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(result.to_dict(), f, indent=2, ensure_ascii=False)

    elif format == "txt":
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(f"Transcription of: {result.input_file}\n")
            f.write(f"Channels: {result.num_channels}\n")
            f.write(f"Language: {result.language}\n")
            f.write(f"Backend: {result.backend}\n")
            f.write("=" * 60 + "\n\n")

            for u in sorted_utterances:
                timestamp = f"[{format_timestamp_vtt(u.start)} --> {format_timestamp_vtt(u.end)}]"
                f.write(f"{timestamp} {u.speaker}:\n{u.text}\n\n")

    elif format == "srt":
        with open(output_path, "w", encoding="utf-8") as f:
            for i, u in enumerate(sorted_utterances, 1):
                f.write(f"{i}\n")
                f.write(f"{format_timestamp(u.start)} --> {format_timestamp(u.end)}\n")
                f.write(f"[{u.speaker}] {u.text}\n\n")

    elif format == "vtt":
        with open(output_path, "w", encoding="utf-8") as f:
            f.write("WEBVTT\n\n")
            for i, u in enumerate(sorted_utterances, 1):
                f.write(f"{i}\n")
                f.write(f"{format_timestamp_vtt(u.start)} --> {format_timestamp_vtt(u.end)}\n")
                f.write(f"<v {u.speaker}>{u.text}\n\n")


def transcribe(
    input_path: str,
    output_path: str | None = None,
    output_format: str = "json",
    model_size: str = "medium",
    language: str | None = None,
    backend: str | None = None,
    min_speakers: int | None = None,
    max_speakers: int | None = None,
    hf_token: str | None = None,
) -> TranscriptionResult:
    """
    Main transcription function.

    Args:
        input_path: Path to input audio file
        output_path: Path for output file (auto-generated if None)
        output_format: Output format (json, txt, srt, vtt)
        model_size: Whisper model size
        language: Language code (auto-detect if None)
        backend: Force specific backend (mlx, whisperx, or auto)
        min_speakers: Minimum speakers per channel
        max_speakers: Maximum speakers per channel
        hf_token: Hugging Face token for pyannote models
    """

    input_path = os.path.abspath(input_path)

    if not os.path.exists(input_path):
        console.print(f"[red]Error: Input file not found: {input_path}[/red]")
        sys.exit(1)

    # Detect or use specified backend
    if backend == "mlx":
        selected_backend = WhisperBackend.MLX
    elif backend == "whisperx":
        selected_backend = WhisperBackend.WHISPERX
    else:
        selected_backend = detect_backend()

    # Get PyTorch device for alignment and diarization
    pytorch_device = get_pytorch_device()

    # Print configuration
    console.print(f"[bold]Backend:[/bold] {selected_backend.value}")
    if selected_backend == WhisperBackend.MLX:
        mlx_model = MLX_MODELS.get(model_size, MLX_MODELS["medium"])
        console.print(f"[bold]Whisper:[/bold] MLX ({mlx_model})")
    else:
        device, compute = get_whisperx_device()
        console.print(f"[bold]Whisper:[/bold] whisperx ({device}, {compute})")
    console.print(f"[bold]PyAnnote:[/bold] {pytorch_device}")
    console.print(f"[bold]Model:[/bold] {model_size}")
    console.print(f"[bold]Input:[/bold] {input_path}")
    console.print()

    # Extract channels
    channel_files = extract_channels(input_path)
    num_channels = len(channel_files)
    temp_files_to_cleanup = [f for idx, f in channel_files if f != input_path]

    try:
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
        ) as progress:

            # Load whisperx model only if using that backend
            whisperx_model = None
            if selected_backend == WhisperBackend.WHISPERX:
                progress.add_task("Loading Whisper model...", total=None)
                device, compute_type = get_whisperx_device()
                whisperx_model = whisperx.load_model(
                    model_size,
                    device,
                    compute_type=compute_type,
                    language=language,
                )

            progress.add_task("Loading alignment model...", total=None)
            align_model, align_metadata = whisperx.load_align_model(
                language_code=language or "en",
                device=pytorch_device,
            )

            progress.add_task("Loading diarization model...", total=None)
            diarize_model = whisperx.DiarizationPipeline(
                use_auth_token=hf_token,
                device=pytorch_device,
            )

        all_utterances = []
        detected_language = language or "en"

        for channel_idx, channel_path in channel_files:
            console.print(f"\n[bold cyan]Processing channel {channel_idx + 1}/{num_channels}...[/bold cyan]")

            utterances, lang = process_channel(
                channel_idx=channel_idx,
                audio_path=channel_path,
                backend=selected_backend,
                model_size=model_size,
                language=language,
                whisperx_model=whisperx_model,
                diarize_model=diarize_model,
                align_model=align_model,
                align_metadata=align_metadata,
                pytorch_device=pytorch_device,
                min_speakers=min_speakers,
                max_speakers=max_speakers,
            )

            all_utterances.extend(utterances)
            detected_language = lang

            console.print(f"  [green]✓[/green] Found {len(utterances)} segments")

        # Create result
        result = TranscriptionResult(
            input_file=input_path,
            num_channels=num_channels,
            language=detected_language,
            backend=selected_backend.value,
            utterances=all_utterances,
        )

        # Generate output path if not provided
        if output_path is None:
            input_stem = Path(input_path).stem
            output_path = f"{input_stem}_transcription.{output_format}"

        # Write output
        write_output(result, output_path, output_format)
        console.print(f"\n[bold green]✓ Output saved to:[/bold green] {output_path}")

        # Print summary
        print_summary(result)

        return result

    finally:
        # Cleanup temp files
        for temp_file in temp_files_to_cleanup:
            try:
                os.unlink(temp_file)
            except OSError:
                pass


def print_summary(result: TranscriptionResult):
    """Print a summary of the transcription."""
    console.print()

    speakers_by_channel: dict[int, set[str]] = {}
    for u in result.utterances:
        if u.channel not in speakers_by_channel:
            speakers_by_channel[u.channel] = set()
        speakers_by_channel[u.channel].add(u.speaker)

    table = Table(title="Transcription Summary")
    table.add_column("Channel", style="cyan")
    table.add_column("Speakers", style="green")
    table.add_column("Segments", style="yellow")

    for channel_idx in sorted(speakers_by_channel.keys()):
        speakers = speakers_by_channel[channel_idx]
        segment_count = sum(1 for u in result.utterances if u.channel == channel_idx)
        table.add_row(
            f"Channel {channel_idx + 1}",
            ", ".join(sorted(speakers)),
            str(segment_count),
        )

    console.print(table)


def main():
    # Combine all available models
    all_models = list(set(WHISPERX_MODELS) | set(MLX_MODELS.keys()))
    all_models.sort()

    parser = argparse.ArgumentParser(
        description="Transcribe audio with speaker diarization (auto-detects best backend)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "input",
        help="Input audio file (mp3, wav, m4a, etc.)",
    )

    parser.add_argument(
        "-o", "--output",
        help="Output file path (auto-generated if not specified)",
    )

    parser.add_argument(
        "-f", "--format",
        choices=["json", "txt", "srt", "vtt"],
        default="json",
        help="Output format",
    )

    parser.add_argument(
        "-m", "--model",
        choices=all_models,
        default="medium",
        help="Whisper model size (larger = more accurate but slower)",
    )

    parser.add_argument(
        "-l", "--language",
        help="Language code (e.g., 'en', 'es', 'fr'). Auto-detected if not specified",
    )

    parser.add_argument(
        "-b", "--backend",
        choices=["auto", "mlx", "whisperx"],
        default="auto",
        help="Whisper backend: auto (detect best), mlx (Apple Silicon), whisperx (CUDA/CPU)",
    )

    parser.add_argument(
        "--min-speakers",
        type=int,
        help="Minimum number of speakers per channel",
    )

    parser.add_argument(
        "--max-speakers",
        type=int,
        help="Maximum number of speakers per channel",
    )

    parser.add_argument(
        "--hf-token",
        help="Hugging Face token for pyannote models (or set HF_TOKEN env var)",
    )

    args = parser.parse_args()

    # Get HF token
    hf_token = None
    hf_token_path = Path.home() / ".cache" / "huggingface" / "token"

    if args.hf_token:
        hf_token = args.hf_token
        console.print("[dim]Using token from --hf-token[/dim]")
    elif hf_token_path.exists():
        hf_token = hf_token_path.read_text().strip()
        console.print("[dim]Using token from huggingface-cli[/dim]")
    elif os.environ.get("HF_TOKEN"):
        hf_token = os.environ.get("HF_TOKEN")
        console.print("[dim]Using token from HF_TOKEN env var[/dim]")

    if not hf_token:
        console.print("[yellow]Warning: No Hugging Face token provided.[/yellow]")
        console.print("[dim]Run: uv run huggingface-cli login[/dim]")
        console.print()

    # Handle backend
    backend = None if args.backend == "auto" else args.backend

    transcribe(
        input_path=args.input,
        output_path=args.output,
        output_format=args.format,
        model_size=args.model,
        language=args.language,
        backend=backend,
        min_speakers=args.min_speakers,
        max_speakers=args.max_speakers,
        hf_token=hf_token,
    )


if __name__ == "__main__":
    main()
