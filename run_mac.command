#!/bin/zsh
cd "$(dirname "$0")"
if [[ ! -d .venv ]]; then
  echo "First run setup with: zsh scripts/setup_mac.sh"
  read '?Press Enter to close'
  exit 1
fi
source .venv/bin/activate
streamlit run app.py
