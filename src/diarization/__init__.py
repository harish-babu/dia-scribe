"""Local audio transcription with speaker diarization."""

from .cli import transcribe, TranscriptionResult, Utterance

__all__ = ["transcribe", "TranscriptionResult", "Utterance"]
