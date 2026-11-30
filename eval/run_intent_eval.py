"""Intent router accuracy on a held-out question set (architecture §6.3).

Runs PII check + `classify_intent` (rules, then the embedding classifier) on every question
in eval/intent_practice.yaml or eval/intent_holdout.yaml and prints accuracy, a confusion
summary, and every miss with its nearest examples. No LLM calls, so no delay is needed.

Run: `python -m eval.run_intent_eval practice|holdout [--all]`
  --all  also print the correct predictions
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import yaml

from app.ingestion.embedder import embed_texts
from app.query.guardrails import classify_intent, detect_pii
from app.query.intent_classifier import load_index
from config.settings import INTENT_HOLDOUT_PATH, INTENT_MIN_SIMILARITY, INTENT_PRACTICE_PATH, INTENT_TOP_K

SETS: dict[str, Path] = {"practice": INTENT_PRACTICE_PATH, "holdout": INTENT_HOLDOUT_PATH}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("set", choices=sorted(SETS))
    parser.add_argument("--all", action="store_true", help="also print correct predictions")
    args = parser.parse_args(argv)

    items = yaml.safe_load(SETS[args.set].read_text(encoding="utf-8"))
    index = load_index()
    vectors = embed_texts([it["question"] for it in items])
    correct = 0
    misses: list[str] = []
    confusion: Counter[tuple[str, str]] = Counter()
    per_intent: Counter[str] = Counter()
    per_intent_ok: Counter[str] = Counter()
    for it, vec in zip(items, vectors):
        q, expected = it["question"], it["intent"]
        per_intent[expected] += 1
        pii = detect_pii(q)
        if pii:
            line = f"  ✗ PII false positive {pii}: {q!r} (expected {expected})"
            misses.append(line)
            confusion[(expected, "pii_blocked")] += 1
            continue
        r = classify_intent(q, vec, index=index)
        confusion[(expected, r.intent)] += 1
        ok = r.intent == expected
        tag = f"[{r.method}{':' + r.rule if r.rule else ''}{', general' if r.general else ''}]"
        if ok:
            correct += 1
            per_intent_ok[expected] += 1
            if args.all:
                print(f"  ✓ {r.intent:12} {tag:28} {q}")
            continue
        nn = "; ".join(f"{n.similarity:.2f} {n.intent}: {n.question}" for n in r.neighbours)
        misses.append(f"  ✗ expected {expected}, got {r.intent} {tag}: {q!r}\n      nearest: {nn}")

    total = len(items)
    print(f"\n{args.set}: {correct}/{total} correct = {correct / total:.1%}"
          f"   (INTENT_TOP_K={INTENT_TOP_K}, INTENT_MIN_SIMILARITY={INTENT_MIN_SIMILARITY})")
    for intent in sorted(per_intent):
        print(f"  {intent:13} {per_intent_ok[intent]}/{per_intent[intent]}")
    wrong = {k: v for k, v in confusion.items() if k[0] != k[1]}
    if wrong:
        print("  confusions (expected → got): " + ", ".join(f"{e}→{g}×{n}" for (e, g), n in sorted(wrong.items())))
    print(f"\nmisses ({len(misses)}):" if misses else "\nno misses")
    for m in misses:
        print(m)
    return 0


if __name__ == "__main__":
    sys.exit(main())
