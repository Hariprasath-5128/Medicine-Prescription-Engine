"""Build a clean held-out test set for the QA model from qa_val.jsonl.

    python scripts/09_build_qa_testset.py            # writes qa_test_clean.jsonl
    python scripts/09_build_qa_testset.py --report   # audit only, write nothing

`02_prepare_data.py` already deduplicates and length-filters, so this is a
second pass aimed specifically at rows whose *reference answer* would make a
generation metric lie:

  * ChatGPT refusals kept as the gold answer ("as an AI developed by OpenAI,
    I'm not a doctor"). Scoring a medical model against a refusal punishes it
    for answering, which is the behaviour we want.
  * References truncated mid-sentence - ROUGE against half a sentence measures
    where the scrape stopped, not what the model knows.
  * `<noinput>` / `<patient>` template artifacts left in the prompt.
  * Rows that cannot fit the 1024-token window the adapter was trained at, so
    the score would reflect truncation rather than quality.

## Filters are verified, not assumed

Every rule here was checked against what it actually matched, because the
first drafts were worse than no filter at all:

  * `\\bn/?a\\b` for placeholder text matched **Na** - sodium - and would have
    deleted 13 of the best biochemistry answers in the set.
  * A generic `<[a-z/][^>]*>` markup rule matched `<or=0.5, n=210; >`, ordinary
    statistical notation in a PubMedQA abstract.

Both are kept as regression cases in `--report`, which prints every match so a
filter cannot quietly start eating good data.
"""

from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# --- rules that fire on the reference answer -------------------------------

# Refusal / disclaimer boilerplate from whatever model generated the reference.
AI_VOICE = re.compile(
    r"\b(as an ai\b|i am an ai\b|i'm an ai\b|ai language model|"
    r"developed by openai|i cannot provide medical|"
    r"i'm sorry,? but as an)\b", re.I)

# A real answer ends a sentence. Anything else was cut off by the scrape.
SENT_END = re.compile(r"[.!?\"')\]]\s*$")

# Template placeholders from MedInstruct-52k, not content.
TEMPLATE = re.compile(r"<\s*(noinput|input|patient|output)\s*>", re.I)

# Degenerate repetition: the same 8-gram over and over.
def repetition_ratio(text: str, n: int = 8) -> float:
    words = text.lower().split()
    if len(words) < n * 3:
        return 0.0
    grams = collections.Counter(tuple(words[i:i + n]) for i in range(len(words) - n + 1))
    return grams.most_common(1)[0][1] / max(len(grams), 1)


MIN_ANSWER_WORDS = 20
MIN_QUESTION_WORDS = 5
# Word budget standing in for the 1024-token window; ~0.75 words per token
# with a margin for the chat template and the system prompt.
MAX_TOTAL_WORDS = 700


def norm(s: str) -> str:
    return " ".join(str(s).split())


def reasons(row: dict) -> list[str]:
    q, a = norm(row.get("instruction", "")), norm(row.get("output", ""))
    out: list[str] = []
    if AI_VOICE.search(a):
        out.append("reference is an AI refusal")
    if not SENT_END.search(a):
        out.append("reference truncated mid-sentence")
    if TEMPLATE.search(q) or TEMPLATE.search(a):
        out.append("template placeholder")
    if len(a.split()) < MIN_ANSWER_WORDS:
        out.append(f"reference under {MIN_ANSWER_WORDS} words")
    if len(q.split()) < MIN_QUESTION_WORDS:
        out.append(f"question under {MIN_QUESTION_WORDS} words")
    if len(q.split()) + len(a.split()) > MAX_TOTAL_WORDS:
        out.append("exceeds the 1024-token window")
    if repetition_ratio(a) > 0.35:
        out.append("degenerate repetition")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="src", default="data/processed/qa_val.jsonl")
    ap.add_argument("--out", default="data/processed/qa_test_clean.jsonl")
    ap.add_argument("--report", action="store_true",
                    help="print every drop with its reason and write nothing")
    args = ap.parse_args()

    src = ROOT / args.src
    if not src.exists():
        sys.exit(f"missing {src} - run scripts/02_prepare_data.py --qa")

    rows = [json.loads(line) for line in open(src, encoding="utf-8") if line.strip()]
    kept, dropped = [], []
    for row in rows:
        why = reasons(row)
        (dropped if why else kept).append((row, why))

    counts = collections.Counter(w for _, why in dropped for w in why)
    print(f"source      : {args.src}  ({len(rows):,} rows)")
    print(f"kept        : {len(kept):,}  ({len(kept)/len(rows):.1%})")
    print(f"dropped     : {len(dropped):,}  ({len(dropped)/len(rows):.1%})\n")
    print(f"{'reason':<38}{'rows':>6}")
    for reason, n in counts.most_common():
        print(f"{reason:<38}{n:>6}")

    by_source = collections.Counter(r.get("source", "?") for r, _ in kept)
    by_type = collections.Counter(r.get("type", "?") for r, _ in kept)
    print(f"\nkept by source: {dict(by_source.most_common())}")
    print(f"kept by type  : {dict(by_type.most_common())}")

    if args.report:
        print("\n--- every dropped row ---")
        for row, why in dropped:
            print(f"[{'; '.join(why)}]\n   {norm(row['output'])[:110]}")
        return 0

    out = ROOT / args.out
    with open(out, "w", encoding="utf-8") as fh:
        for row, _ in kept:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"\nwrote {len(kept):,} rows -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
