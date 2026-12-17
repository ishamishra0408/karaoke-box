#!/bin/bash
# Starts the site at http://localhost:8765 (installs packages and audio models on first run).
cd "$(dirname "$0")" || exit 1
if curl -s "http://127.0.0.1:${PORT:-8765}/" | grep -q "<title>Karaoke Box</title>"; then
  echo "Already running. Open http://localhost:${PORT:-8765}"; exit 0
fi
if ! .venv/bin/python -c "import demucs, fastapi, faster_whisper, pedalboard, yt_dlp" 2>/dev/null; then
  command -v uv >/dev/null || { echo "uv is missing. Install it with: brew install uv"; exit 1; }
  uv venv --clear --managed-python --python cpython-3.11-macos-aarch64 .venv &&
    uv pip install --python .venv/bin/python -r requirements.txt &&
    .venv/bin/python -c "from demucs.pretrained import get_model; get_model('htdemucs')" &&
    .venv/bin/python -c "from app.words import _load; _load()" || exit 1
  .venv/bin/python -c "from app.fine import fetch; fetch()" || echo "The word timing model didn't download. The first song will try again."
fi
exec .venv/bin/python -m uvicorn app.server:app --host 127.0.0.1 --port "${PORT:-8765}" --timeout-graceful-shutdown 3
