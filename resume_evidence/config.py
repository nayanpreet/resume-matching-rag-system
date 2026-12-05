from dataclasses import dataclass
import os


@dataclass(frozen=True)
class Settings:
    model: str = os.environ.get("RESUME_LLM", "qwen2.5:3b")
    ollama_url: str = os.environ.get("OLLAMA_URL", "http://localhost:11434")
    retrieval: str = "lexical"  # lexical or dense
    mode: str = "fast"  # fast or deep
    max_deep_checks: int = 2
    max_context_chars: int = 16000
    top_k_per_atom: int = 3
    timeout_seconds: int = 600
