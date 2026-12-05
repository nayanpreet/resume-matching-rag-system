#!/bin/zsh
set -e
cd "$(dirname "$0")/.."
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
printf '\nSetup succeeded. Run: ollama pull qwen2.5:3b\n'
printf 'Then: source .venv/bin/activate && streamlit run app.py\n'
