"""Example: python -m resume_evidence.cli --resume path.txt --job jd.txt"""
import argparse
from pathlib import Path
from .config import Settings
from .engine import analyze_files
from .ollama import OllamaClient
from .reports import json_bytes


def main():
    parser = argparse.ArgumentParser(description="Fast local RAG resume evidence analysis")
    parser.add_argument("--resume", nargs="+", type=Path, required=True)
    parser.add_argument("--job", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("outputs/assessment.json"))
    parser.add_argument("--model", default="qwen2.5:3b")
    parser.add_argument("--mode", choices=["fast", "deep"], default="fast")
    parser.add_argument("--retrieval", choices=["lexical", "dense"], default="lexical")
    args = parser.parse_args()
    settings = Settings(model=args.model, mode=args.mode, retrieval=args.retrieval)
    client = OllamaClient(model=settings.model, base_url=settings.ollama_url)
    models = client.check()
    if not any(m == settings.model or m.split(":")[0] == settings.model for m in models):
        raise SystemExit(f"Model {settings.model!r} not installed. Try: ollama pull {settings.model}")
    files = [(p.name, p.read_bytes()) for p in args.resume]
    report = analyze_files(files, args.job.read_text(encoding="utf-8"), client, settings)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(json_bytes(report))
    print("Assessment saved:", args.output)
    for item in report["resumes"]:
        print(item["name"], item["counts"], "review:", item["review_count"])
    print("Total seconds:", report["diagnostics"]["total_seconds"],
          "LLM calls:", report["diagnostics"]["total_llm_calls"])


if __name__ == "__main__":
    main()
