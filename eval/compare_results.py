"""Compare behaviour-eval results (architecture §6.8 item 6).

Reads eval/results/<name>.json files written by eval/run_behaviour_eval.py and prints a
markdown table per set (behaviour accuracy, wrongly answered, wrongly refused, errors, LLM
calls), then every question whose outcome differs between the configs.

Run: `python -m eval.compare_results [name ...]` (default: every file in eval/results/).
"""

from __future__ import annotations

import argparse
import json
import sys

from config.settings import EVAL_RESULTS_DIR


def load(names: list[str]) -> list[dict]:
    paths = [EVAL_RESULTS_DIR / f"{n}.json" for n in names] if names else sorted(EVAL_RESULTS_DIR.glob("*.json"))
    return [json.loads(p.read_text(encoding="utf-8")) for p in paths]


def pct(x: float | None) -> str:
    return "—" if x is None else f"{x:.1%}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("names", nargs="*")
    args = parser.parse_args(argv)
    results = load(args.names)
    if not results:
        print(f"no results in {EVAL_RESULTS_DIR}")
        return 1

    print("| Config | Set | Run / total | Behaviour accuracy | Wrongly answered | Wrongly refused | Errors | LLM calls |")
    print("|---|---|---|---|---|---|---|---|")
    for r in results:
        rows = [(name, s["summary"]) for name, s in r["sets"].items()] + [("overall", r["overall"])]
        for set_name, s in rows:
            print(f"| {r['config']} | {set_name} | {s['run']} / {s['total']} | {s['correct']}/{s['run']} = {pct(s['accuracy'])} "
                  f"| {len(s['wrongly_answered'])} | {len(s['wrongly_refused'])} | {len(s['errors'])} | {s['llm_calls']} |")
    for r in results:
        note = f"; stopped early: {r['stopped_early']}" if r.get("stopped_early") else ""
        print(f"\n{r['config']}: switches {r['switches']}, model {r['model']}, LLM requests {r.get('llm_requests')}, "
              f"tokens {r.get('llm_tokens')}{note}")

    if len(results) >= 2:
        by_q: dict[str, dict[str, dict]] = {}
        for r in results:
            for s in r["sets"].values():
                for it in s["items"]:
                    by_q.setdefault(it["question"], {})[r["config"]] = it
        names = [r["config"] for r in results]
        diffs = [(q, v) for q, v in by_q.items() if len({v[n]["kind"] for n in names if n in v}) > 1]
        print(f"\nQuestions whose outcome differs ({len(diffs)}):\n")
        print("| Question | Expected | " + " | ".join(names) + " |")
        print("|---|---|" + "---|" * len(names))
        for q, v in diffs:
            expected = next(iter(v.values()))["expected"]
            cells = []
            for n in names:
                it = v.get(n)
                cells.append("not run" if it is None else f"{'✓' if it['correct'] else '✗'} {it['kind']} ({it['stage']})")
            print(f"| {q} | {expected} | " + " | ".join(cells) + " |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
