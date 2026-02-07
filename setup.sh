#!/bin/bash
# Setup script for diarization tool
# Optimized for Apple Silicon Macs

set -e

echo "=== Diarization Tool Setup ==="
echo

# Check for uv
if ! command -v uv &> /dev/null; then
    echo "Installing uv..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    echo "Please restart your terminal or run: source ~/.bashrc (or ~/.zshrc)"
    echo "Then run this script again."
    exit 1
fi

echo "✓ uv is installed"

# Check for ffmpeg (required by pydub)
if ! command -v ffmpeg &> /dev/null; then
    echo
    echo "ffmpeg is required but not installed."
    echo "Install it with: brew install ffmpeg"
    exit 1
fi

echo "✓ ffmpeg is installed"

# Create virtual environment and install dependencies
echo
echo "Creating virtual environment and installing dependencies..."
uv sync

echo
echo "=== Setup Complete ==="
echo
echo "Before first use, you need to:"
echo "1. Create a free Hugging Face account at https://huggingface.co"
echo "2. Accept the model terms at:"
echo "   - https://huggingface.co/pyannote/speaker-diarization-3.1"
echo "   - https://huggingface.co/pyannote/segmentation-3.0"
echo "3. Create an access token at https://huggingface.co/settings/tokens"
echo "4. Set your token: export HF_TOKEN='your_token_here'"
echo
echo "Usage examples:"
echo "  uv run transcribe audio.mp3"
echo "  uv run transcribe audio.mp3 -f txt -m large-v3"
echo "  uv run transcribe audio.mp3 --max-speakers 3 -o output.json"
echo
echo "For help: uv run transcribe --help"
