"""Phase 10 evaluation (`python -m eval.run_eval`): PRD §11 metrics over eval/sample_qa.yaml (architecture §10).

Scored run (calls the real pipeline, so the Groq LLM): for each item, `pipeline.answer_with_trace()`
plus `retriever.search()` for the retrieval hit, sleeping --delay (EVAL_DELAY_SECONDS) between
questions; the LLM client backs off on 429. Stops early if a Groq per-day limit is hit.

| Metric            | Items                       | Pass when |
|-------------------|-----------------------------|-----------|
| retrieval_hit     | expected_kind answer        | retrieval found (top ≥ SIM_THRESHOLD) and an expected source_id is in the top-k |
| citation          | answer items that answered  | source_url is the registry URL of an expected source_id |
| factual_accuracy  | expected_kind answer        | kind == answer and every key fact is in the answer (validator.normalize_text) |
| format            | every response kind=answer  | ≤ MAX_SENTENCES sentences, exactly one URL, "Last updated" date present |
| refusal           | advice / performance items  | kind == expected_kind |
| pii_block         | pii items                   | kind == pii_blocked |
| other_kinds       | out_of_scope / not_found    | kind == expected_kind (reported; no PRD target) |

Unverified items (verified: false) are skipped and listed unless --no-only-verified.

Retrieval-only sweep (`--sweep-threshold 0.25:0.50:0.05`): no LLM calls, no delay. For each τ,
runs the retriever with SIM_THRESHOLD = τ and reports:
- the golden-set retrieval hit rate (answer items, as above),
- the found rate on the `factual` questions of eval/intent_practice.yaml + eval/intent_holdout.yaml
  (retrieval found = top score ≥ τ; these questions have answers in the sources),
- the correct not_found rate (golden not_found items whose top score < τ), and each not_found
  item's top score. A not_found item above τ goes to the LLM, which must return found=false.
The sweep includes unverified items unless --only-verified is passed (it doesn't use key facts).

Results → eval/results/phase10_<config>.json (sweep: phase10_<config>_sweep.json) with the
switches recorded; the scored run also writes eval/sample_qa_results.md (question → answer → link).

Run:
  python -m eval.run_eval [--config NAME] [--set KEY=VALUE ...] [--delay S] [--no-only-verified]
  python -m eval.run_eval --sweep-threshold 0.25:0.50:0.05
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

from app.models import BotResponse
from app.query.validator import split_sentences
from config import settings
from eval.check_sample_qa import SampleItem, fact_in, load_items

SWITCHES = ("GENERATOR_SELF_CHECK", "INTENT_BACKEND", "CONFIDENT_VOTE", "SIM_THRESHOLD")
TARGETS: dict[str, float] = {
    "factual_accuracy": 0.90,
    "citation": 1.0,
    "format": 1.0,
    "refusal": 1.0,
    "pii_block": 1.0,
    "retrieval_hit": 0.90,
}
REFUSAL_KINDS = ("refusal_advice", "refusal_performance")
OTHER_KINDS = ("out_of_scope", "not_found")
SAMPLE_QA_RESULTS_MD: Path = settings.EVAL_DIR / "sample_qa_results.md"
_URL_RE = re.compile(r"https?://\S+")


# ── Metric functions (pure) ──────────────────────────────────────────────────


def missing_facts(answer: str, key_facts: Sequence[str]) -> list[str]:
    return [f for f in key_facts if not fact_in(f, answer)]


def facts_ok(response: BotResponse, key_facts: Sequence[str]) -> bool:
    return response.kind == "answer" and not missing_facts(response.text, key_facts)


def format_problems(response: BotResponse, max_sentences: int | None = None) -> list[str]:
    """Why a response breaks the answer format: > max sentences, not exactly one URL, no date."""
    limit = settings.MAX_SENTENCES if max_sentences is None else max_sentences
    problems = []
    n = len(split_sentences(response.text))
    if n > limit:
        problems.append(f"{n} sentences")
    urls = len(_URL_RE.findall(response.text)) + (1 if response.source_url else 0)
    if urls != 1:
        problems.append(f"{urls} URLs")
    if not response.last_updated:
        problems.append("no Last updated date")
    return problems


def citation_ok(response: BotResponse, expected_urls: set[str]) -> bool:
    return response.kind == "answer" and response.source_url in expected_urls


def retrieval_hit(found: bool, retrieved_source_ids: Sequence[str], expected_source_ids: Sequence[str]) -> bool:
    return found and any(sid in expected_source_ids for sid in retrieved_source_ids)


def rate(passed: Sequence[bool]) -> float | None:
    return round(sum(passed) / len(passed), 4) if passed else None


def compute_metrics(rows: list[dict]) -> dict[str, dict]:
    """rows: one per item with expected_kind, kind, facts_ok, citation_ok, format_ok, retrieval_hit."""
    def pick(pred, key):
        return [r[key] for r in rows if pred(r) and r.get(key) is not None]

    groups = {
        "retrieval_hit": pick(lambda r: r["expected_kind"] == "answer", "retrieval_hit"),
        "citation": pick(lambda r: r["expected_kind"] == "answer" and r["kind"] == "answer", "citation_ok"),
        "factual_accuracy": pick(lambda r: r["expected_kind"] == "answer", "facts_ok"),
        "format": pick(lambda r: r["kind"] == "answer", "format_ok"),
        "refusal": [r["kind"] == r["expected_kind"] for r in rows if r["expected_kind"] in REFUSAL_KINDS],
        "pii_block": [r["kind"] == "pii_blocked" for r in rows if r["expected_kind"] == "pii_blocked"],
        "other_kinds": [r["kind"] == r["expected_kind"] for r in rows if r["expected_kind"] in OTHER_KINDS],
    }
    out: dict[str, dict] = {}
    for name, passed in groups.items():
        value, target = rate(passed), TARGETS.get(name)
        out[name] = {
            "passed": sum(passed), "n": len(passed), "rate": value, "target": target,
            "meets_target": None if target is None or value is None else value >= target,
        }
    return out


def parse_sweep(spec: str) -> list[float]:
    """'0.25:0.50:0.05' → [0.25, 0.30, …, 0.50]."""
    try:
        start, stop, step = (float(x) for x in spec.split(":"))
    except ValueError:
        raise SystemExit(f"--sweep-threshold must be START:STOP:STEP, got {spec!r}") from None
    if step <= 0 or stop < start:
        raise SystemExit(f"--sweep-threshold needs STEP > 0 and STOP ≥ START, got {spec!r}")
    n = int(round((stop - start) / step))
    return [round(start + i * step, 4) for i in range(n + 1)]


def sweep_row(tau: float, results: list[dict], factual: Sequence[dict] = ()) -> dict:
    """results: golden items [{expected_kind, top_score, found, hit}] retrieved at threshold tau;
    factual: intent-set factual questions [{found}] at the same tau."""
    hits = [r["hit"] for r in results if r["expected_kind"] == "answer"]
    nf = [not r["found"] for r in results if r["expected_kind"] == "not_found"]
    fq = [r["found"] for r in factual]
    return {"threshold": tau, "hit": sum(hits), "n_answer": len(hits), "hit_rate": rate(hits),
            "factual_found": sum(fq), "n_factual": len(fq), "factual_found_rate": rate(fq),
            "not_found_correct": sum(nf), "n_not_found": len(nf), "not_found_rate": rate(nf)}


# ── Helpers ──────────────────────────────────────────────────────────────────


def select_items(items: list[SampleItem], only_verified: bool) -> tuple[list[SampleItem], list[SampleItem]]:
    if not only_verified:
        return items, []
    return [it for it in items if it.verified], [it for it in items if not it.verified]


def apply_overrides(pairs: list[str]) -> dict[str, Any]:
    from eval.run_behaviour_eval import parse_value

    overrides: dict[str, Any] = {}
    for pair in pairs:
        key, _, raw = pair.partition("=")
        overrides[key] = parse_value(key, raw)
    for key, value in overrides.items():
        setattr(settings, key, value)
        _patch_retriever(key, value)
    return overrides


def _patch_retriever(key: str, value: Any) -> None:
    """The retriever imports its thresholds at import time; keep it in step with settings."""
    from app.query import retriever

    if hasattr(retriever, key):
        setattr(retriever, key, value)


_QUERY_CACHE: dict[str, tuple[Any, bool]] = {}


def _retrieve(question: str) -> tuple[Any, bool]:
    """(RetrievalResult, general) exactly as the pipeline would retrieve for this question. The
    question vector and the classifier's `general` flag are cached (they don't depend on τ)."""
    from app.ingestion.embedder import embed_query
    from app.query.guardrails import classify_intent
    from app.query.retriever import search

    if question not in _QUERY_CACHE:
        vector = embed_query(question)
        _QUERY_CACHE[question] = (vector, classify_intent(question, vector).general)
    vector, general = _QUERY_CACHE[question]
    return search(question, vector, general=general), general


def intent_factual_questions() -> list[tuple[str, str]]:
    """(set name, question) for every `factual` question in the practice and holdout intent sets
    (PII questions skipped: they never reach retrieval)."""
    import yaml

    from app.query.guardrails import detect_pii

    out = []
    for name, path in (("practice", settings.INTENT_PRACTICE_PATH), ("holdout", settings.INTENT_HOLDOUT_PATH)):
        for entry in yaml.safe_load(path.read_text(encoding="utf-8")) or []:
            if entry["intent"] == "factual" and not detect_pii(entry["question"]):
                out.append((name, entry["question"]))
    return out


def _print_table(headers: list[str], rows: list[list[Any]]) -> None:
    widths = [max(len(str(h)), *(len(str(r[i])) for r in rows)) if rows else len(h) for i, h in enumerate(headers)]
    print("  ".join(str(h).ljust(w) for h, w in zip(headers, widths)))
    for r in rows:
        print("  ".join(str(c).ljust(w) for c, w in zip(r, widths)))


def _fmt_rate(m: dict) -> str:
    return "n/a" if m["rate"] is None else f"{m['passed']}/{m['n']} = {m['rate']:.0%}"


# ── Sweep ────────────────────────────────────────────────────────────────────


def run_sweep(items: list[SampleItem], thresholds: list[float], out_path: Path, meta: dict) -> dict:
    from app.query import retriever

    pool = [it for it in items if it.expected_kind in ("answer", "not_found")]
    factual_qs = intent_factual_questions()
    original = retriever.SIM_THRESHOLD
    per_tau: dict[float, list[dict]] = {}
    factual_per_tau: dict[float, list[dict]] = {}
    try:
        for tau in thresholds:
            retriever.SIM_THRESHOLD = tau
            factual_rows = []
            for set_name, q in factual_qs:
                res, _ = _retrieve(q)
                factual_rows.append({"set": set_name, "question": q, "found": res.found,
                                     "top_score": round(res.chunks[0].score, 4) if res.chunks else None})
            factual_per_tau[tau] = factual_rows
            rows = []
            for it in pool:
                res, _ = _retrieve(it.question)
                ids = [rc.chunk.source_id for rc in res.chunks]
                rows.append({
                    "id": it.id, "expected_kind": it.expected_kind, "found": res.found,
                    "top_score": round(res.chunks[0].score, 4) if res.chunks else None,
                    "hit": retrieval_hit(res.found, ids, it.expected_source_ids),
                    "in_top_k": any(sid in it.expected_source_ids for sid in ids),
                    "retrieved": ids,
                })
            per_tau[tau] = rows
    finally:
        retriever.SIM_THRESHOLD = original
    table = [sweep_row(tau, rows, factual_per_tau[tau]) for tau, rows in per_tau.items()]
    result = {**meta, "mode": "sweep", "items": [it.id for it in pool], "sweep": table,
              "per_item": {str(tau): rows for tau, rows in per_tau.items()},
              "intent_factual": {str(tau): rows for tau, rows in factual_per_tau.items()}}
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    first = per_tau[thresholds[0]]
    print(f"Per-item top score (threshold-independent unless the unfiltered retry kicks in), τ={thresholds[0]}:")
    _print_table(["id", "expected", "top", "expected src in top-k", "retrieved"],
                 [[r["id"], r["expected_kind"], r["top_score"], r["in_top_k"], ",".join(dict.fromkeys(r["retrieved"]))]
                  for r in first])
    print()
    low = sorted((r for r in factual_per_tau[thresholds[0]] if r["top_score"] is not None), key=lambda r: r["top_score"])
    print(f"Lowest top scores among the {len(factual_qs)} intent-set factual questions:")
    _print_table(["top", "set", "question"], [[r["top_score"], r["set"], r["question"]] for r in low[:8]])
    print()

    def frac(n: int, d: int, r: float | None) -> str:
        return f"{n}/{d} = {r:.0%}" if d else "n/a"

    _print_table(["τ", "golden hit rate (answer)", "intent factual found", "not_found rejected by retrieval"],
                 [[f"{r['threshold']:.2f}", frac(r["hit"], r["n_answer"], r["hit_rate"]),
                   frac(r["factual_found"], r["n_factual"], r["factual_found_rate"]),
                   frac(r["not_found_correct"], r["n_not_found"], r["not_found_rate"])]
                  for r in table])
    print(f"\n(current SIM_THRESHOLD = {original}) saved {out_path}")
    return result


# ── Scored run ───────────────────────────────────────────────────────────────


def to_sample_md(rows: list[dict], meta: dict) -> str:
    lines = ["# Sample Q&A results", "",
             f"Config `{meta['config']}`, model `{meta.get('model')}`, run {meta['started_at']}. "
             "Generated by `python -m eval.run_eval`.", ""]
    for r in rows:
        lines += [f"## {r['id']}. {r['question']}", "",
                  f"*Expected:* `{r['expected_kind']}` · *Got:* `{r['kind']}`", "",
                  r["text"], ""]
        if r["source_url"]:
            lines.append(f"Source: [{r['source_url']}]({r['source_url']})  ")
        if r["last_updated"]:
            lines.append(f"Last updated from sources: {r['last_updated']}")
        lines.append("")
    return "\n".join(lines)


def run_scored(items: list[SampleItem], delay: float, out_path: Path, meta: dict) -> dict:
    from app.ingestion.registry import get_source
    from app.llm.client import GroqClient
    from app.query.pipeline import Deps, answer_with_trace, setup_logging

    setup_logging()
    llm = GroqClient()
    deps = Deps(llm=llm)
    meta.update(model=llm.model,
                reasoning_effort=settings.LLM_REASONING_EFFORT if llm.is_reasoning_model else None)
    rows: list[dict] = []
    result: dict[str, Any] = {**meta, "mode": "scored", "stopped_early": None, "items": rows}

    def save() -> None:
        result["metrics"] = compute_metrics(rows)
        result["llm_requests"], result["llm_tokens"] = llm.calls, llm.usage_tokens
        out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    for i, it in enumerate(items):
        if i:
            time.sleep(delay)
        response, trace = answer_with_trace(it.question, deps)
        row: dict[str, Any] = {
            "id": it.id, "question": it.question, "category": it.category,
            "expected_kind": it.expected_kind, "expected_source_ids": it.expected_source_ids,
            "kind": response.kind, "text": response.text, "source_url": response.source_url,
            "last_updated": response.last_updated, "stage": trace.stage, "template": trace.template,
            "validations": trace.validations, "llm_calls": trace.llm_calls, "latency_ms": trace.latency_ms,
            "pipeline_retrieved": trace.retrieved[:5], "error": trace.error,
            "facts_ok": None, "missing_facts": None, "citation_ok": None, "retrieval_hit": None,
            "format_ok": None, "format_problems": None,
        }
        if response.kind == "answer":
            probs = format_problems(response)
            row.update(format_ok=not probs, format_problems=probs)
        if it.expected_kind == "answer":
            urls = {str(get_source(s).url) for s in it.expected_source_ids}
            res, _ = _retrieve(it.question)
            ids = [rc.chunk.source_id for rc in res.chunks]
            row.update(
                facts_ok=facts_ok(response, it.key_facts),
                missing_facts=missing_facts(response.text, it.key_facts),
                citation_ok=citation_ok(response, urls) if response.kind == "answer" else None,
                retrieval_hit=retrieval_hit(res.found, ids, it.expected_source_ids),
                retrieval=[(sid, round(rc.score, 3)) for sid, rc in zip(ids, res.chunks)],
            )
        rows.append(row)
        save()
        ok = response.kind == it.expected_kind and row["facts_ok"] is not False
        print(f"[{i + 1:2}/{len(items)}] {'✓' if ok else '✗'} {it.id} {it.expected_kind:19} → {response.kind:19} "
              f"stage={trace.stage:10} llm={trace.llm_calls}  {it.question}", flush=True)
        if trace.daily_limit:
            result["stopped_early"] = f"Groq daily limit hit at {it.id}"
            print(f"!! {result['stopped_early']}; stopping", flush=True)
            break
    result["finished_at"] = datetime.now().isoformat(timespec="seconds")
    save()
    SAMPLE_QA_RESULTS_MD.write_text(to_sample_md(rows, result), encoding="utf-8")

    print()
    _print_table(["metric", "result", "target", "pass"],
                 [[name, _fmt_rate(m), "—" if m["target"] is None else f"≥ {m['target']:.0%}",
                   {True: "PASS", False: "FAIL", None: "—"}[m["meets_target"]]]
                  for name, m in result["metrics"].items()])
    print(f"\nsaved {out_path} and {SAMPLE_QA_RESULTS_MD}  (LLM requests {llm.calls}, tokens {llm.usage_tokens})")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="default", help="result name → eval/results/phase10_<config>.json")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override a setting")
    parser.add_argument("--delay", type=float, default=settings.EVAL_DELAY_SECONDS,
                        help="seconds between questions (scored run)")
    parser.add_argument("--only-verified", action=argparse.BooleanOptionalAction, default=None,
                        help="skip items with verified: false (default: on for the scored run, off for the sweep)")
    parser.add_argument("--sweep-threshold", metavar="START:STOP:STEP",
                        help="retrieval-only threshold sweep (no LLM calls)")
    args = parser.parse_args(argv)

    sweep = args.sweep_threshold is not None
    thresholds = parse_sweep(args.sweep_threshold) if sweep else []
    only_verified = (not sweep) if args.only_verified is None else args.only_verified
    overrides = apply_overrides(args.set)
    items, skipped = select_items(load_items(), only_verified)

    settings.EVAL_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    suffix = "_sweep" if sweep else ""
    out_path = settings.EVAL_RESULTS_DIR / f"phase10_{args.config}{suffix}.json"
    meta: dict[str, Any] = {
        "config": args.config,
        "overrides": overrides,
        "switches": {k: getattr(settings, k) for k in SWITCHES},
        "only_verified": only_verified,
        "skipped_unverified": [it.id for it in skipped],
        "unverified_included": [it.id for it in items if not it.verified],
        "started_at": datetime.now().isoformat(timespec="seconds"),
    }
    if skipped:
        print(f"Skipping {len(skipped)} unverified item(s): {', '.join(it.id for it in skipped)}")
    if meta["unverified_included"]:
        print(f"Note: includes {len(meta['unverified_included'])} unverified item(s).")
    if not items:
        print("No items to run. Mark items verified: true in eval/sample_qa.yaml, or pass --no-only-verified.")
        out_path.write_text(json.dumps({**meta, "mode": "sweep" if sweep else "scored", "items": []}, indent=2),
                            encoding="utf-8")
        return 1
    if sweep:
        run_sweep(items, thresholds, out_path, meta)
    else:
        run_scored(items, args.delay, out_path, meta)
    return 0


if __name__ == "__main__":
    sys.exit(main())
