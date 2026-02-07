# Local Audio Transcription with Speaker Diarization

Transcribe multi-channel audio files locally with speaker identification. Optimized for Apple Silicon Macs.

## Features

- **100% Local**: No data leaves your machine
- **Multi-channel support**: Each channel processed with its own diarization
- **Multiple speakers per channel**: Identifies different speakers within each channel
- **Multiple output formats**: JSON, TXT, SRT, VTT
- **Apple Silicon optimized**: Uses MPS acceleration on M-series chips

## Prerequisites

- macOS with Apple Silicon (M1/M2/M3/M4)
- Python 3.10-3.12
- ffmpeg (`brew install ffmpeg`)
- Hugging Face account (free) for pyannote model access

## Setup

```bash
# Run the setup script
./setup.sh

# Or manually:
uv sync
```

### Hugging Face Token Setup

The diarization models require accepting terms on Hugging Face:

1. Create account at https://huggingface.co
2. Accept terms at:
   - https://huggingface.co/pyannote/speaker-diarization-3.1
   - https://huggingface.co/pyannote/segmentation-3.0
3. Create token at https://huggingface.co/settings/tokens
4. Set environment variable:
   ```bash
   export HF_TOKEN='hf_your_token_here'
   ```

## Usage

```bash
# Basic usage (outputs JSON)
uv run transcribe recording.mp3

# Specify output format
uv run transcribe recording.mp3 -f txt
uv run transcribe recording.mp3 -f srt
uv run transcribe recording.mp3 -f vtt

# Use larger model for better accuracy
uv run transcribe recording.mp3 -m large-v3

# Specify language (skip auto-detection)
uv run transcribe recording.mp3 -l en

# Limit speakers per channel
uv run transcribe recording.mp3 --min-speakers 2 --max-speakers 4

# Custom output path
uv run transcribe recording.mp3 -o my_transcript.json

# Force CPU (if MPS causes issues)
uv run transcribe recording.mp3 -d cpu
```

## Command Line Options

| Option | Default | Description |
|--------|---------|-------------|
| `-o, --output` | auto | Output file path |
| `-f, --format` | json | Output format: json, txt, srt, vtt |
| `-m, --model` | medium | Model: tiny, base, small, medium, large-v2, large-v3 |
| `-l, --language` | auto | Language code (en, es, fr, etc.) |
| `-d, --device` | auto | Device: auto, mps, cuda, cpu |
| `--min-speakers` | none | Min speakers per channel |
| `--max-speakers` | none | Max speakers per channel |
| `--hf-token` | env | Hugging Face token |

## Output Format

### JSON
```json
{
  "input_file": "/path/to/audio.mp3",
  "num_channels": 2,
  "language": "en",
  "utterances": [
    {
      "channel": 0,
      "speaker": "CH1_SPEAKER_00",
      "start": 0.5,
      "end": 2.3,
      "text": "Hello, how are you?"
    }
  ]
}
```

### TXT
```
[00:00:00.500 --> 00:00:02.300] CH1_SPEAKER_00:
Hello, how are you?

[00:00:02.500 --> 00:00:04.100] CH1_SPEAKER_01:
I'm doing well, thanks!
```

## Model Sizes

| Model | Size | Speed | Accuracy |
|-------|------|-------|----------|
| tiny | ~39 MB | Fastest | Basic |
| base | ~74 MB | Fast | Good |
| small | ~244 MB | Moderate | Better |
| medium | ~769 MB | Slow | Great |
| large-v2 | ~1.5 GB | Slowest | Best |
| large-v3 | ~1.5 GB | Slowest | Best |

For M-series Macs, `medium` offers a good balance. Use `large-v3` for important transcriptions.

## Troubleshooting

### MPS errors
If you see Metal/MPS errors, try forcing CPU:
```bash
uv run transcribe audio.mp3 -d cpu
```

### Memory issues with large files
Use a smaller model:
```bash
uv run transcribe large_file.mp3 -m small
```

### pyannote model access denied
Ensure you've accepted the model terms on Hugging Face and your token is set correctly.
