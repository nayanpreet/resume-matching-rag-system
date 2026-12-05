"""Streamlit interface. Run: streamlit run app.py"""
import json
import time
from collections import Counter
import streamlit as st
from resume_evidence.config import Settings
from resume_evidence.engine import analyze_files
from resume_evidence.groq_client import GroqClient
from resume_evidence.ollama import OllamaClient, ModelError
from resume_evidence.requirements_engine import requirement_from_user_lines
from resume_evidence.reports import json_bytes, pdf_bytes

st.set_page_config(page_title="EvidenceMatch | Resume RAG", page_icon="📑", layout="wide")
st.markdown("""<style>
.block-container{max-width:1240px;padding-top:1.6rem}
[data-testid="stMetricValue"]{font-size:1.8rem}
</style>""", unsafe_allow_html=True)
st.title("EvidenceMatch")
st.caption("Local or cloud-assisted, citation-validated resume qualification assessment · not an automated hiring tool")

with st.sidebar:
    st.subheader("Analysis settings")
    cloud = st.radio("Inference provider", ["Local Ollama", "Groq cloud (free-tier limits)"]).startswith("Groq")
    consent = st.checkbox("I authorize sending this JD and resume evidence to Groq; use synthetic or redacted data.") if cloud else False
    model = st.text_input("Ollama model", value="qwen2.5:3b", help="Install with: ollama pull qwen2.5:3b")
    if cloud: model = "openai/gpt-oss-120b"
    mode = st.radio("Analysis mode", ["Fast (recommended)", "Deep (targeted rechecks)"], index=0)
    retrieval = st.selectbox("Retrieval method", ["Lexical BM25 + TF-IDF (instant)", "Lexical + local embeddings (extra install)"])
    st.markdown("---")
    st.markdown("**Privacy** — local mode processes documents locally; cloud mode transmits selected evidence and JD to Groq. The app does not automatically save resumes or reports to disk.")
    st.markdown("**Speed** — typical path: one requirement extraction call, one batch assessment call per resume.")
    st.markdown("**Interpretation** — *Not established* means the supplied resume did not document the qualification.")

left, right = st.columns([1, 1.1], gap="large")
with left:
    st.subheader("1. Resume documents")
    uploads = st.file_uploader("Upload one or more versions of your own resume", type=["pdf", "docx", "txt"], accept_multiple_files=True)
    st.caption("PDF, DOCX, TXT · maximum 12 resumes · text-based PDF only")
with right:
    st.subheader("2. Job description")
    jd_upload = st.file_uploader("Optional JD text file", type=["txt"], accept_multiple_files=False)
    jd = st.text_area("Paste a complete job description", height=210,
                      value=jd_upload.getvalue().decode("utf-8-sig", errors="replace") if jd_upload else "",
                      placeholder="Paste qualifications and preferred requirements here...")

with st.expander("Advanced: manually select exact JD requirement lines (optional)"):
    st.caption("Each nonempty line must occur verbatim within your JD. Overrides produce flat qualifications; use automatic extraction for compound AND/OR logic.")
    overrides = st.text_area("Exact source phrases, one per line", height=95)

analyze = st.button("Analyze resumes", type="primary", use_container_width=True)
if analyze:
    if not uploads:
        st.error("Upload at least one resume.")
    elif cloud and not consent:
        st.error("Cloud processing requires explicit consent.")
    elif len(jd.strip()) < 30:
        st.error("Paste a complete job description of at least 30 characters.")
    else:
        st.session_state.pop("last_report", None)
        settings = Settings(model=model.strip(), mode="fast" if mode.startswith("Fast") else "deep",
                            retrieval="dense" if retrieval.startswith("Lexical +") else "lexical")
        try:
            client = GroqClient(settings.model) if cloud else OllamaClient(model=settings.model, base_url=settings.ollama_url, timeout=settings.timeout_seconds)
            with st.status("Running analysis", expanded=True) as status:
                started = time.perf_counter()
                bar = st.progress(0, text="Checking inference provider…")
                detail = st.empty()
                def update_progress(percent, stage, done, total):
                    bar.progress(int(percent), text=f"{int(percent)}% — {stage}")
                    elapsed = time.perf_counter() - started
                    count = f" | Atomic conditions assessed: {done}/{total}" if total else ""
                    detail.caption(f"Elapsed at last update: {elapsed:.1f}s{count}")
                installed = client.check()
                if settings.model not in installed and not any(s == settings.model + ":latest" for s in installed):
                    raise ModelError(f"Model {settings.model!r} is not installed. In Terminal: ollama pull {settings.model}")
                reqs = requirement_from_user_lines(overrides, jd) if overrides.strip() else None

                sources = [(f.name, f.getvalue()) for f in uploads]
                report = analyze_files(sources, jd, client, settings, requirements=reqs, progress=update_progress)
                st.session_state["last_report"] = report
                status.update(label="Analysis complete", state="complete", expanded=False)
        except (ValueError, RuntimeError, OSError, ModelError) as exc:
            st.error(str(exc))
        except Exception as exc:
            st.error(f"Unexpected error: {exc}")

report = st.session_state.get("last_report")
if report:
    st.divider()
    st.subheader("Assessment results")
    meta = report["diagnostics"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Total runtime", f"{meta['total_seconds']:.1f} s")
    c2.metric("LLM calls", meta["total_llm_calls"])
    c3.metric("Resume versions", len(report["resumes"]))
    if len(report["resumes"]) > 1:
        st.caption("Version comparison is for self-improvement, not for ranking or screening candidates.")
        comparison = []
        for r in report["resumes"]:
            comparison.append({"Version": r["name"], "Supported": r["counts"]["supported"],
                               "Partial": r["counts"]["partial"], "Not established": r["counts"]["not_established"],
                               "Manual reviews": r["review_count"]})
        st.dataframe(comparison, hide_index=True, use_container_width=True)
    for i, res in enumerate(report["resumes"]):
        st.markdown(f"### {res['name']}")
        metrics = st.columns(5)
        for col, (label, value) in zip(metrics, [
            ("Supported", res["counts"]["supported"]), ("Partial", res["counts"]["partial"]),
            ("Not established", res["counts"]["not_established"]),
            ("Review flags", res["review_count"]), ("Atomic conditions", res["atomic_count"]) ]):
            col.metric(label, value)
        t_qual, t_gap, t_diag, t_exports = st.tabs(["Qualification evidence", "Improvement ideas", "Diagnostics", "Export"])
        with t_qual:
            only = st.selectbox("Filter", ["All", "Supported", "Partial", "Not established", "Manual review"], key=f"filter{i}")
            rows = res["requirements"]
            if only == "Manual review":
                rows = [r for r in rows if r["manual_review"]]
            elif only != "All":
                rows = [r for r in rows if r["status"] == only.lower().replace(" ", "_")]
            for r in rows:
                symbol = {"supported": "✅", "partial": "🟡", "not_established": "⚪"}[r["status"]]
                with st.expander(f"{symbol} {r['id']}: {r['source'][:150]}", expanded=r["manual_review"]):
                    st.caption(f"{r['priority'].title()} · {r['status'].replace('_',' ').title()}" + (" · Manual review recommended" if r["manual_review"] else ""))
                    for a in r["atoms"]:
                        st.markdown(f"**{a['qualification']}** — {a['status'].replace('_', ' ').title()}")
                        st.write(a["reason"])
                        for q in a["evidence"]:
                            st.markdown(f"> “{q['quote']}”")
                            st.caption(f"Verified quote · {q['evidence_id']} · section: {q['section']}")
                        if a["missing_conditions"]:
                            st.write("Not established: " + "; ".join(a["missing_conditions"]))
                        for flag in a["review_flags"]:
                            st.warning(flag)
                    for flag in r["review_flags"]:
                        st.warning(flag)
        with t_gap:
            st.write("These prompts identify what to verify or document; they do not invent accomplishments.")
            improvements = []
            for r in res["requirements"]:
                if r["status"] == "supported" and not r["manual_review"]:
                    continue
                bits = [m for a in r["atoms"] for m in a["missing_conditions"]]
                if bits:
                    suggestion = "Verify or document: " + "; ".join(dict.fromkeys(bits))
                else:
                    suggestion = "If you possess this qualification, add a truthful, specific example with context and outcomes. Otherwise, consider developing it."
                improvements.append({"Qualification": r["source"], "Current evidence": r["status"].replace("_", " "),
                                     "Next action": suggestion})
            if improvements:
                st.dataframe(improvements, hide_index=True, use_container_width=True)
            else:
                st.success("No missing or flagged evidence identified by this run. Still review the findings.")
        with t_diag:
            st.json({"overall": meta, "resume": res["diagnostics"], "model": res["model"],
                     "mode": res["mode"], "retrieval": res["retrieval"]}, expanded=1)
            st.info("A real citation can still be semantically insufficient. Semantic warnings are advisory; this release has not validated an independent NLI classifier.")
        with t_exports:
            st.download_button("Download this resume's JSON", json_bytes(res),
                               file_name=f"assessment_{i+1}.json", mime="application/json", key=f"json{i}")
            try:
                st.download_button("Download PDF evidence report", pdf_bytes(res),
                                   file_name=f"assessment_{i+1}.pdf", mime="application/pdf", key=f"pdf{i}")
            except Exception as exc:
                st.error(f"PDF export error: {exc}")
    st.download_button("Download all assessments as JSON", json_bytes(report),
                       file_name="all_assessments.json", mime="application/json")
    st.caption("Limitations: Scanned PDFs require OCR; a 3B model may misinterpret complex JD logic; semantic relevance requires human judgment; runtime depends on Mac hardware and model loading.")
