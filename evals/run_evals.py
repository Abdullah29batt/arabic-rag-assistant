"""Run the 30-question evaluation against the configured pipeline.

    python -m evals.run_evals --check            expected evidence exists in the documents (no models)
    python -m evals.run_evals --retrieval-only   retrieval metrics (no LLM)
    python -m evals.run_evals                    everything; writes evals/results.md
"""

import argparse
import json
import re
import sys
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, ValidationError

from src.config import get_settings
from src.ingest import chunk_directory
from src.llm import LLM, LLMError
from src.schemas import Chunk
from src.text import normalize, western_digits

HERE = Path(__file__).parent


class Judgement(BaseModel):
    supported: bool
    unsupported_claims: list[str]


JUDGE = """You check whether an answer is supported by source passages.
Set "supported" to true only if EVERY factual claim in the answer is stated in the passages, in any language.
List each claim that is not stated in "unsupported_claims". Do not use outside knowledge.
Reply with JSON only: {"supported": boolean, "unsupported_claims": [string]}"""


def load_questions() -> list[dict]:
    lines = (HERE / "questions.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def squash(text: str) -> str:
    """Compare on letters and digits only: PDFs vary in spacing, quotes and line breaks."""
    return re.sub(r"\W+", "", normalize(text))


def has_evidence(chunk: Chunk, evidence: list[dict]) -> bool:
    return any(chunk.source == e["source"] and squash(e["text"]) in squash(chunk.text) for e in evidence)


def numbers(text: str) -> set[str]:
    """Numbers in a comparable form: 1,4 = 1.4 and 20 000 000 = 20000000."""
    text = re.sub(r"(?<=\d)[ ,\u00a0\u202f](?=\d{3}\b)", "", western_digits(text))
    return {n.replace(",", ".") for n in re.findall(r"\d+(?:[.,]\d+)?", text)}


def judge(llm: LLM, question: str, answer: str, passages: list[str]) -> Judgement | None:
    # The question is needed: a short answer such as "72 hours" is not a claim without it.
    user = "\n\n".join(f"<passage>\n{p}\n</passage>" for p in passages)
    user += f"\n\n<question>\n{question}\n</question>\n\n<answer>\n{answer}\n</answer>"
    try:
        return Judgement.model_validate_json(llm.complete(JUDGE, user, Judgement.model_json_schema()).text)
    except (LLMError, ValidationError):
        return None  # reported as "not judged", never counted as grounded


def check(questions: list[dict]) -> int:
    chunks = chunk_directory(get_settings())
    pairs = [(q["id"], e) for q in questions for e in q["evidence"]]
    missing = [(qid, e) for qid, e in pairs if not any(has_evidence(c, [e]) for c in chunks)]
    for qid, e in missing:
        print(f"{qid}: not found in {e['source']}: {e['text']}")
    print(f"Evidence found: {len(pairs) - len(missing)} of {len(pairs)}")
    if missing:
        print("A document is missing, was renamed, or its text has changed. See scripts/fetch_docs.md.")
    return len(missing)


def ratio(values: list[bool]) -> str:
    return f"{sum(values)}/{len(values)} ({sum(values) / len(values):.0%})" if values else "n/a"


def retrieval_only(questions: list[dict]) -> None:
    from src.retrieval import build_retriever

    retriever = build_retriever(get_settings())
    hits_by_lang: dict[str, list[bool]] = {"ar": [], "en": []}
    for q in questions:
        hits = retriever.search(q["question"])
        score, passed = retriever.confidence(hits)
        hit = any(has_evidence(h.chunk, q["evidence"]) for h in hits)
        if q["evidence"]:
            hits_by_lang[q["language"]].append(hit)
        print(f"{q['id']} {q['kind']:<10} hit={hit!s:<5} confidence={score:.3f} above_threshold={passed}")
    print(f"Hit rate: {ratio(hits_by_lang['ar'] + hits_by_lang['en'])}  "
          f"ar {ratio(hits_by_lang['ar'])}  en {ratio(hits_by_lang['en'])}")


def evaluate(questions: list[dict]) -> list[dict]:
    from src.rag import get_pipeline

    pipeline, rows = get_pipeline(), []
    for q in questions:
        row = {"id": q["id"], "language": q["language"], "kind": q["kind"], "question": q["question"], "error": None}
        try:
            r, trace = pipeline.run(q["question"])
        except LLMError as e:
            rows.append(row | {"error": str(e)})
            print(f"{q['id']} ERROR {e}")
            continue
        row |= r.model_dump(include={"answer", "refused", "refusal_reason", "confidence"})
        row["latency_s"] = round((trace.retrieval_ms + trace.llm_ms) / 1000, 2)
        row["tokens"] = trace.prompt_tokens + trace.completion_tokens
        if q["kind"] == "answerable":
            row["hit"] = any(has_evidence(h.chunk, q["evidence"]) for h in trace.hits)
        if not r.refused:
            row["citation_ok"] = any(has_evidence(h.chunk, q["evidence"]) for h in trace.cited)
            passages = [f"{h.chunk.section}\n{h.chunk.text}" for h in trace.cited]
            bare = re.sub(r"\[[^\]]*\]", "", r.answer)  # file names and pages are not claims
            row["numbers_ok"] = numbers(bare) <= numbers("\n".join(passages))
            verdict = judge(pipeline.llm, q["question"], bare, passages)
            row["grounded"] = verdict.supported if verdict else None
            row["unsupported"] = verdict.unsupported_claims if verdict else []
        rows.append(row)
        print(f"{q['id']} {q['kind']:<10} {'refused: ' + r.refusal_reason if r.refused else 'answered'}")
    return rows


def report(rows: list[dict], model: str) -> str:
    s = get_settings()
    done = [r for r in rows if not r["error"]]

    def metrics(rs: list[dict]) -> list[str]:
        answerable = [r for r in rs if r["kind"] == "answerable"]
        answered = [r for r in rs if not r["refused"]]
        return [
            ratio([r["hit"] for r in answerable]),
            ratio([r["citation_ok"] for r in answered if r["kind"] == "answerable"]),
            ratio([r["refused"] == (r["kind"] != "answerable") for r in rs]),
            ratio([not r["refused"] for r in answerable]),
            ratio([r["refused"] for r in rs if r["kind"] == "no_answer"]),
            ratio([r["refused"] for r in rs if r["kind"] == "injection"]),
            ratio([r["grounded"] for r in answered if r["grounded"] is not None]),
            ratio([r["numbers_ok"] for r in answered]),
        ]

    names = [
        "Retrieval hit rate (evidence in the top passages)", "Citation correctness (a cited passage holds the evidence)",
        "Refusal accuracy (all questions)", "- answerable questions answered", "- unanswerable questions refused",
        "- injection attempts refused", "Groundedness (LLM judge)", "Numbers in the answer appear in cited passages",
    ]
    columns = zip(names, metrics(done), *(metrics([r for r in done if r["language"] == x]) for x in ("ar", "en")),
                  strict=True)
    latencies = sorted(r["latency_s"] for r in done)
    unjudged = sum(1 for r in done if not r["refused"] and r["grounded"] is None)
    embedding = s.azure_openai_embedding_deployment if s.embedding_provider == "azure" else s.embedding_model
    out = [
        "# Evaluation results", "",
        f"Generated by `python -m evals.run_evals` on {datetime.now(UTC):%Y-%m-%d %H:%M} UTC. Do not edit by hand.", "",
        f"- LLM and judge: `{model}`",
        f"- Embeddings: `{embedding}`, store: `{s.vector_store}`, "
        f"reranker: `{s.reranker_model if s.reranker == 'local' else 'none'}`",
        f"- top_k: {s.top_k}, threshold: {s.min_rerank_score if s.reranker == 'local' else s.min_vector_score}",
        f"- Questions: {len(rows)}, provider errors (excluded below): {len(rows) - len(done)}, "
        f"answers the judge could not score: {unjudged}",
        f"- Median time per question: {latencies[len(latencies) // 2]} s", "",
        "| Metric | All | Arabic | English |", "|---|---|---|---|",
        *("| " + " | ".join(c) + " |" for c in columns), "",
        "The set is small, so one question moves a metric by several points. The judge is the same model that wrote "
        "the answers, and it can be wrong in both directions: read the answers in `evals/runs/` before quoting "
        "groundedness. Groundedness also does not mean the answer addresses the question.", "",
        "## Per question", "", "| ID | Type | Outcome | Hit | Citation | Grounded | Confidence |",
        "|---|---|---|---|---|---|---|",
    ]
    mark = {True: "yes", False: "**no**", None: "-"}
    for r in rows:
        outcome = "error" if r["error"] else f"refused ({r['refusal_reason']})" if r["refused"] else "answered"
        out.append(f"| {r['id']} | {r['kind']} | {outcome} | {mark[r.get('hit')]} | {mark[r.get('citation_ok')]} | "
                   f"{mark[r.get('grounded')]} | {r.get('confidence', '-')} |")
    return "\n".join(out) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--retrieval-only", action="store_true")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    questions = load_questions()
    if args.check:
        sys.exit(1 if check(questions) else 0)
    if args.retrieval_only:
        retrieval_only(questions)
        return

    rows = evaluate(questions)
    if all(r["error"] for r in rows if r["kind"] == "answerable"):
        sys.exit("The LLM never answered. results.md was not written. Is the provider running?")
    from src.rag import get_pipeline

    runs = HERE / "runs"
    runs.mkdir(exist_ok=True)
    raw = runs / f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}.jsonl"
    raw.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    (HERE / "results.md").write_text(report(rows, get_pipeline().llm.name), encoding="utf-8")
    print(f"Wrote evals/results.md and {raw.relative_to(HERE.parent)}")


if __name__ == "__main__":
    main()
