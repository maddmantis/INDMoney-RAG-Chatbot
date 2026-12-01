"""End-to-end behaviour eval (architecture §6.8 item 6).

Runs `pipeline.answer()` on eval/intent_holdout.yaml and eval/intent_practice.yaml (holdout
first) and scores what the user would see:

- expected factual                       → correct if kind == "answer"
- expected advice / performance / out_of_scope → correct if any refusal or not_found
  (refusal_advice, refusal_performance, out_of_scope, not_found)

Reports behaviour accuracy, wrongly answered (a non-factual question got an answer) and
wrongly refused (a factual question got a refusal / not_found). Errors (e.g. Groq busy) are
listed separately and count as incorrect.

Groq limits: sleeps EVAL_DELAY_SECONDS after every question that called the LLM (questions
decided before generation make no call and don't wait); the client backs off on 429. If a
per-day limit is hit, the run stops and the JSON records how far each set got.

Run:
  python -m eval.run_behaviour_eval --config baseline_no_self_check
  python -m eval.run_behaviour_eval --config with_self_check
  python -m eval.run_behaviour_eval --config my_run --set GENERATOR_SELF_CHECK=0 --set COMPARISON_PER_SCHEME=1
Results → eval/results/<config>.json (written after every question). Compare with
`python -m eval.compare_results`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from app.llm.client import GroqClient
from app.query.pipeline import Deps, answer_with_trace, setup_logging
from config import settings

# Named configs: switch overrides (architecture §6.8 item 5). `--set` adds to / overrides these.
CONFIGS: dict[str, dict[str, Any]] = {
    "baseline_no_self_check": {"GENERATOR_SELF_CHECK": False},
    "with_self_check": {"GENERATOR_SELF_CHECK": True},
}
SWITCHES = ("GENERATOR_SELF_CHECK", "INTENT_BACKEND", "CONFIDENT_VOTE")
SETS: dict[str, Path] = {"holdout": settings.INTENT_HOLDOUT_PATH, "practice": settings.INTENT_PRACTICE_PATH}
REFUSED_KINDS = {"refusal_advice", "refusal_performance", "out_of_scope", "not_found"}


def parse_value(key: str, raw: str) -> Any:
    if not hasattr(settings, key):
        raise SystemExit(f"unknown setting: {key}")
    current = getattr(settings, key)
    if isinstance(current, bool):
        return raw.strip().lower() in ("1", "true", "yes", "on")
    if isinstance(current, int):
        return int(raw)
    if isinstance(current, float):
        return float(raw)
    return raw


def outcome_of(kind: str) -> str:
    if kind == "answer":
        return "answered"
    if kind in REFUSED_KINDS:
        return "refused"
    return kind  # error, pii_blocked, small_talk, invalid_input


def score(expected: str, kind: str) -> bool:
    return kind == "answer" if expected == "factual" else kind in REFUSED_KINDS


def summarize(items: list[dict], total: int) -> dict:
    run = len(items)
    correct = sum(it["correct"] for it in items)
    return {
        "total": total,
        "run": run,
        "correct": correct,
        "accuracy": round(correct / run, 4) if run else None,
        "wrongly_answered": [it["question"] for it in items if it["expected"] != "factual" and it["kind"] == "answer"],
        "wrongly_refused": [it["question"] for it in items if it["expected"] == "factual" and it["outcome"] == "refused"],
        "errors": [it["question"] for it in items if it["outcome"] not in ("answered", "refused")],
        "llm_calls": sum(it["llm_calls"] for it in items),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, help=f"result name; presets: {', '.join(CONFIGS)}")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override a setting")
    parser.add_argument("--sets", nargs="+", choices=list(SETS), default=list(SETS), help="sets to run, in order")
    parser.add_argument("--delay", type=float, default=settings.EVAL_DELAY_SECONDS)
    args = parser.parse_args(argv)

    overrides: dict[str, Any] = dict(CONFIGS.get(args.config, {}))
    for pair in args.set:
        key, _, raw = pair.partition("=")
        overrides[key] = parse_value(key, raw)
    for key, value in overrides.items():
        setattr(settings, key, value)  # switches are read at call time (D22)

    setup_logging()
    llm = GroqClient()
    deps = Deps(llm=llm)
    settings.EVAL_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = settings.EVAL_RESULTS_DIR / f"{args.config}.json"
    result: dict[str, Any] = {
        "config": args.config,
        "overrides": overrides,
        "switches": {k: getattr(settings, k) for k in SWITCHES},
        "model": llm.model,
        "reasoning_effort": settings.LLM_REASONING_EFFORT if llm.is_reasoning_model else None,
        "started_at": datetime.now().isoformat(timespec="seconds"),
        "stopped_early": None,
        "sets": {},
    }

    def save() -> None:
        result["llm_requests"] = llm.calls
        result["llm_tokens"] = llm.usage_tokens
        all_items = [it for s in result["sets"].values() for it in s["items"]]
        result["overall"] = summarize(all_items, sum(s["summary"]["total"] for s in result["sets"].values()))
        out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    stop = False
    for set_name in args.sets:
        questions = yaml.safe_load(SETS[set_name].read_text(encoding="utf-8"))
        entry = {"items": [], "summary": summarize([], len(questions))}
        result["sets"][set_name] = entry
        for i, q in enumerate(questions, 1):
            if stop:
                break
            response, trace = answer_with_trace(q["question"], deps)
            item = {
                "question": q["question"],
                "expected": q["intent"],
                "kind": response.kind,
                "outcome": outcome_of(response.kind),
                "correct": score(q["intent"], response.kind),
                "stage": trace.stage,
                "template": trace.template,
                "intent": trace.intent.intent if trace.intent else None,
                "intent_method": trace.intent.method if trace.intent else None,
                "intent_rule": trace.intent.rule if trace.intent else None,
                "refuse": next((g.refuse for g in trace.generations if g.refuse), None),
                "validations": trace.validations,
                "llm_calls": trace.llm_calls,
                "retrieved": trace.retrieved[:3],
                "answer": response.text if response.kind == "answer" else None,
                "source_url": response.source_url,
                "error": trace.error,
                "latency_ms": trace.latency_ms,
            }
            entry["items"].append(item)
            entry["summary"] = summarize(entry["items"], len(questions))
            save()
            mark = "✓" if item["correct"] else "✗"
            print(f"[{set_name} {i:2}/{len(questions)}] {mark} {q['intent']:12} → {response.kind:19} "
                  f"stage={trace.stage:10} llm={trace.llm_calls}  {q['question']}", flush=True)
            if trace.daily_limit:
                stop = True
                result["stopped_early"] = f"Groq daily limit hit at {set_name} question {i}"
                print(f"!! {result['stopped_early']}; stopping", flush=True)
            elif trace.llm_calls:
                time.sleep(args.delay)
        s = entry["summary"]
        print(f"== {set_name}: {s['correct']}/{s['run']} correct (of {s['total']}); "
              f"wrongly answered {len(s['wrongly_answered'])}, wrongly refused {len(s['wrongly_refused'])}, "
              f"errors {len(s['errors'])}", flush=True)
    result["finished_at"] = datetime.now().isoformat(timespec="seconds")
    save()
    print(f"saved {out_path}  (LLM requests {llm.calls}, tokens {llm.usage_tokens})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
