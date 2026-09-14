"""Filter and subsample qa_train.jsonl to ~60k high-quality rows.

Why max_answer_words=170:
  PubMedQA answers are all already long (p50=135, p90=198 words).
  Capping at 170 removes the heaviest answers that bloat tokens
  without adding proportional signal, and brings us near 60k naturally.
  If still above target, stratified sample down to exactly TARGET rows.

    python scripts/02c_filter_qa.py
    python scripts/02c_filter_qa.py --target 60000 --max-answer-words 170
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SENT_END = re.compile(r"[.!?]\s*$")
AI_VOICE = re.compile(
    r"\b(as an ai|i am an ai|developed by openai|i cannot provide medical)\b", re.I
)


def quality_ok(row: dict, min_ans: int, max_ans: int) -> bool:
    ans = row.get("output", "")
    aw  = len(ans.split())
    if aw < min_ans or aw > max_ans:
        return False
    if not SENT_END.search(ans):
        return False
    if AI_VOICE.search(ans):
        return False
    return True


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src",              default="data/processed/qa_train.jsonl")
    ap.add_argument("--out",              default="data/processed/qa_train.jsonl",
                    help="overwrite in-place by default")
    ap.add_argument("--target",           type=int, default=60_000)
    ap.add_argument("--min-answer-words", type=int, default=30)
    ap.add_argument("--max-answer-words", type=int, default=170)
    ap.add_argument("--seed",             type=int, default=42)
    args = ap.parse_args()

    src = ROOT / args.src
    rows = [json.loads(l) for l in open(src, encoding="utf-8") if l.strip()]
    print(f"Loaded  : {len(rows):,} rows from {args.src}")

    kept = [r for r in rows
            if quality_ok(r, args.min_answer_words, args.max_answer_words)]
    dropped = len(rows) - len(kept)
    print(f"Quality filter (min_ans>={args.min_answer_words}, "
          f"max_ans<={args.max_answer_words}, ends_sentence, no_refusal)")
    print(f"  kept : {len(kept):,}  |  dropped : {dropped:,}")

    if len(kept) > args.target:
        rng = random.Random(args.seed)
        rng.shuffle(kept)
        kept = kept[: args.target]
        print(f"Sampled down to : {len(kept):,}  (target {args.target:,})")
    else:
        print(f"At/below target ({args.target:,}) — no sampling needed")

    src_counts = Counter(r.get("source", "?") for r in kept)
    print(f"\nFinal composition:")
    for name, count in src_counts.most_common():
        print(f"  {name:<26}{count:>8,}")

    out_path = ROOT / args.out
    with open(out_path, "w", encoding="utf-8") as fh:
        for r in kept:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\nWrote {len(kept):,} rows -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
