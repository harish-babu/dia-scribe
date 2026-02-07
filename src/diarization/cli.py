#!/usr/bin/env python3
"""
Local audio transcription with speaker diarization.
Supports multi-channel audio with multiple speakers per channel.
Optimized for Apple Silicon (M-series) Macs.
"""

import argparse
import json
import os
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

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
    utterances: list[Utterance] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "input_file": self.input_file,
            "num_channels": self.num_channels,
            "language": self.language,
            "utterances": [u.to_dict() for u in self.utterances],
        }


def get_device() -> tuple[str, str]:
    """
    Detect the best available devices for inference.

    Returns:
        tuple: (whisper_device, pytorch_device)
        - whisper_device: Device for whisperx/faster-whisper (only cpu or cuda)
        - pytorch_device: Device for pyannote/alignment models (cpu, cuda, or mps)
    """
    if torch.cuda.is_available():
        return "cuda", "cuda"
    elif torch.backends.mps.is_available():
        # whisperx uses ctranslate2 which doesn't support MPS
        # but pyannote can use MPS for acceleration
        return "cpu", "mps"
    return "cpu", "cpu"


def get_compute_type(device: str) -> str:
    """Get appropriate compute type for the whisper device."""
    if device == "cuda":
        return "float16"
    # CPU uses int8 for faster inference
    return "int8"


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


def process_channel(
    channel_idx: int,
    audio_path: str,
    model,
    diarize_model,
    align_model,
    align_metadata,
    device: str,
    min_speakers: int | None,
    max_speakers: int | None,
) -> list[Utterance]:
    """Process a single channel: transcribe, align, and diarize."""

    # Load audio
    audio = whisperx.load_audio(audio_path)

    # Transcribe
    result = model.transcribe(audio, batch_size=16)
    detected_language = result.get("language", "en")

    # Align whisper output
    result = whisperx.align(
        result["segments"],
        align_model,
        align_metadata,
        audio,
        device,
        return_char_alignments=False,
    )

    # Diarize
    diarize_kwargs = {}
    if min_speakers is not None:
        diarize_kwargs["min_speakers"] = min_speakers
    if max_speakers is not None:
        diarize_kwargs["max_speakers"] = max_speakers

    diarize_segments = diarize_model(audio, **diarize_kwargs)

    # Assign speakers to segments
    result = whisperx.assign_word_speakers(diarize_segments, result)

    # Convert to Utterance objects
    utterances = []
    for segment in result.get("segments", []):
        speaker = segment.get("speaker", "UNKNOWN")
        # Prefix speaker with channel number for clarity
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
    """Convert seconds to SRT/VTT timestamp format."""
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

    # Sort utterances by start time for timeline view
    sorted_utterances = sorted(result.utterances, key=lambda u: u.start)

    if format == "json":
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(result.to_dict(), f, indent=2, ensure_ascii=False)

    elif format == "txt":
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(f"Transcription of: {result.input_file}\n")
            f.write(f"Channels: {result.num_channels}\n")
            f.write(f"Language: {result.language}\n")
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
    device: str | None = None,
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
        device: Compute device (auto-detect if None)
        min_speakers: Minimum speakers per channel
        max_speakers: Maximum speakers per channel
        hf_token: Hugging Face token for pyannote models
    """

    input_path = os.path.abspath(input_path)

    if not os.path.exists(input_path):
        console.print(f"[red]Error: Input file not found: {input_path}[/red]")
        sys.exit(1)

    # Auto-detect devices
    # whisperx uses ctranslate2 which only supports cpu/cuda
    # pyannote can use mps on Apple Silicon
    if device is None or device == "auto":
        whisper_device, pytorch_device = get_device()
    elif device == "mps":
        # User requested MPS but whisper can't use it
        whisper_device = "cpu"
        pytorch_device = "mps"
    else:
        whisper_device = device
        pytorch_device = device

    compute_type = get_compute_type(whisper_device)

    console.print(f"[bold]Whisper device:[/bold] {whisper_device} (compute: {compute_type})")
    console.print(f"[bold]PyAnnote device:[/bold] {pytorch_device}")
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

            # Load models
            progress.add_task("Loading Whisper model...", total=None)
            model = whisperx.load_model(
                model_size,
                whisper_device,
                compute_type=compute_type,
                language=language,
            )

            progress.add_task("Loading alignment model...", total=None)
            # Load alignment model (use English as default, will be updated per channel)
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
                model=model,
                diarize_model=diarize_model,
                align_model=align_model,
                align_metadata=align_metadata,
                device=pytorch_device,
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

    # Count speakers per channel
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
    parser = argparse.ArgumentParser(
        description="Transcribe audio with speaker diarization (runs locally)",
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
        choices=["tiny", "base", "small", "medium", "large-v2", "large-v3"],
        default="medium",
        help="Whisper model size (larger = more accurate but slower)",
    )

    parser.add_argument(
        "-l", "--language",
        help="Language code (e.g., 'en', 'es', 'fr'). Auto-detected if not specified",
    )

    parser.add_argument(
        "-d", "--device",
        choices=["auto", "mps", "cuda", "cpu"],
        default="auto",
        help="Compute device. 'auto' detects MPS on Apple Silicon",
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

    # Handle device
    device = None if args.device == "auto" else args.device

    # Get HF token - prefer huggingface-cli cache, then args, then env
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
        console.print("[dim]Or set HF_TOKEN environment variable[/dim]")
        console.print()

    transcribe(
        input_path=args.input,
        output_path=args.output,
        output_format=args.format,
        model_size=args.model,
        language=args.language,
        device=device,
        min_speakers=args.min_speakers,
        max_speakers=args.max_speakers,
        hf_token=hf_token,
    )


if __name__ == "__main__":
    main()
