"""Run: python scripts/check_install.py"""
import importlib
import sys
import requests

print("Python:", sys.version)
for module in ["streamlit", "requests", "pypdf", "docx", "sklearn", "reportlab", "pytest"]:
    try:
        mod = importlib.import_module(module)
        print(f"{module}: OK ({getattr(mod, '__version__', 'installed')})")
    except ImportError:
        print(f"{module}: MISSING")
try:
    body = requests.get("http://localhost:11434/api/tags", timeout=4).json()
    print("Ollama: running; available models:", [m["name"] for m in body.get("models", [])])
except Exception:
    print("Ollama: unavailable; launch Ollama or run ollama serve")
