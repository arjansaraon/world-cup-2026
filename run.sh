#!/usr/bin/env bash
set -e

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
BACKEND="$PROJECT_DIR/backend"

echo "==> 2026 World Cup Model"
echo ""

# Create venv if needed
if [ ! -d "$PROJECT_DIR/.venv" ]; then
  echo "==> Creating Python virtual environment..."
  python3 -m venv "$PROJECT_DIR/.venv"
fi

source "$PROJECT_DIR/.venv/bin/activate"

echo "==> Installing dependencies..."
pip install -q -r "$BACKEND/requirements.txt"

echo ""
echo "==> Starting server at http://localhost:8000"
echo "    Open http://localhost:8000 in your browser"
echo ""

cd "$BACKEND"
uvicorn main:app --reload --host 0.0.0.0 --port 8000
