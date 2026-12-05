"""One local Ollama API client; no external API keys or network endpoints."""
import json
import time
from urllib.parse import urlparse
import requests


class ModelError(RuntimeError):
    pass


class OllamaClient:
    def __init__(self, model: str = "qwen2.5:3b", base_url: str = "http://localhost:11434", timeout: int = 600):
        parsed = urlparse(base_url)
        if parsed.scheme != "http" or parsed.hostname not in {"localhost", "127.0.0.1", "::1"}:
            raise ValueError("This local-only release only accepts a localhost Ollama URL")
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.calls = 0
        self.metrics: list[dict] = []

    def check(self) -> list[str]:
        try:
            res = requests.get(f"{self.base_url}/api/tags", timeout=4)
            res.raise_for_status()
            return [m.get("name", "") for m in res.json().get("models", [])]
        except requests.RequestException as exc:
            raise ModelError("Ollama is not running. Open the Ollama app or run `ollama serve` in a separate terminal.") from exc

    def json_chat(self, system: str, user: str, max_tokens: int = 1900) -> dict:
        self.calls += 1
        started = time.perf_counter()
        payload = {
            "model": self.model,
            "stream": False,
            "format": "json",
            "keep_alive": "15m",
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "options": {"temperature": 0, "num_ctx": 8192, "num_predict": max_tokens},
        }
        try:
            response = requests.post(f"{self.base_url}/api/chat", json=payload, timeout=self.timeout)
            response.raise_for_status()
            body = response.json()
        except requests.RequestException as exc:
            raise ModelError(f"Local Ollama request failed: {exc}. Check `ollama list`, the selected model, and available RAM.") from exc
        except ValueError as exc:
            raise ModelError(f"Ollama returned an invalid API response: {exc}") from exc
        self.metrics.append({
            "wall_seconds": round(time.perf_counter() - started, 2),
            "prompt_tokens": body.get("prompt_eval_count"),
            "output_tokens": body.get("eval_count"),
            "model_load_seconds": round(body.get("load_duration", 0) / 1e9, 3),
            "prompt_eval_seconds": round(body.get("prompt_eval_duration", 0) / 1e9, 3),
            "generation_seconds": round(body.get("eval_duration", 0) / 1e9, 3),
        })
        raw = body.get("message", {}).get("content", "")
        try:
            obj = json.loads(raw)
        except (TypeError, json.JSONDecodeError) as exc:
            raise ModelError("The model returned malformed or truncated JSON. Retry or select a model with stronger JSON instruction following.") from exc
        if not isinstance(obj, dict):
            raise ModelError("Ollama JSON response was not an object")
        return obj
