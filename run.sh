#!/usr/bin/env bash
# Quick start script for development.
#
# Usage:
#   chmod +x run.sh
#   ./run.sh

set -e

# create venv if missing
if [ ! -d "venv" ]; then
    echo " Creating virtual environment..."
    python3 -m venv venv
fi

# activate venv
source venv/bin/activate

# install deps
echo " Installing dependencies..."
pip install -q -r requirements.txt

# load env
if [ -f .env ]; then
    export $(grep -v '^#' .env | xargs)
fi

# run
echo " Starting Naija ASR API on http://localhost:8000"
echo "   Docs: http://localhost:8000/docs"
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
