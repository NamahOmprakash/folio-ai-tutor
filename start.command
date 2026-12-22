#!/bin/bash
# macOS: double-click this file. macOS/Linux terminal: ./start.command
# Installs whatever is missing, then opens the tutor in the browser.
set -e
cd "$(dirname "$0")"
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
PORT="${PORT:-8000}"
if curl -sf "http://127.0.0.1:$PORT" >/dev/null 2>&1; then
  echo "Something is already running on port $PORT. Stop it (Ctrl+C in its window), then run this again."; exit 1
fi

PY=""
for p in python3.13 python3.12 python3.11 python3.10 python3; do
  if command -v "$p" >/dev/null && "$p" -c 'import sys; sys.exit(not (3,10) <= sys.version_info[:2])' 2>/dev/null; then PY="$p"; break; fi
done
if [ -z "$PY" ]; then echo "Python 3.10 or newer is needed: https://www.python.org/downloads/"; exit 1; fi

if [ ! -x .venv/bin/python ]; then echo "Creating the Python environment..."; "$PY" -m venv .venv; fi
echo "Checking Python packages..."
.venv/bin/python -m pip install -q --disable-pip-version-check -r requirements.txt

if ! command -v ollama >/dev/null; then
  if command -v brew >/dev/null; then echo "Installing Ollama..."; brew install ollama
  else echo "Install Ollama from https://ollama.com/download, then run this again."; exit 1; fi
fi
if ! curl -sf http://localhost:11434/api/tags >/dev/null; then
  echo "Starting Ollama..."
  nohup ollama serve >/dev/null 2>&1 &
  for _ in $(seq 30); do curl -sf http://localhost:11434/api/tags >/dev/null && break; sleep 1; done
fi
# Use a chat model that is already installed; download one only if there is none.
installed() { ollama show "$1" >/dev/null 2>&1; }
if [ -z "$CHAT_MODEL" ]; then
  MEM_GB=$(( $(sysctl -n hw.memsize 2>/dev/null || echo 0) / 1073741824 ))
  if installed gemma3:4b; then CHAT_MODEL=gemma3:4b
  elif [ "$MEM_GB" -ge 16 ] && installed gemma2:9b; then CHAT_MODEL=gemma2:9b
  elif installed llama3.2:3b; then CHAT_MODEL=llama3.2:3b
  else CHAT_MODEL=gemma3:4b; fi
fi
export CHAT_MODEL
for m in nomic-embed-text "$CHAT_MODEL"; do
  installed "$m" || { echo "Downloading $m (first time only)..."; ollama pull "$m"; }
done
echo "Chat model: $CHAT_MODEL"

URL="http://127.0.0.1:$PORT"
echo; echo "AI Tutor: $URL   (press Ctrl+C to stop)"
if command -v open >/dev/null; then
  (until curl -sf "$URL" >/dev/null; do sleep 1; done; open "$URL") &
fi
exec .venv/bin/python -m uvicorn app.main:app --port "$PORT"
