"""Optional extra cleaning pass over the recommender splits.

    python scripts/02b_clean_dataset.py            # writes recommender_*_clean.csv
    python scripts/02b_clean_dataset.py --in-place # overwrite the pinned splits

Drops reviews that are too short to carry a symptom description, and reviews
about the pharmacy rather than the drug. Both are noise for a condition
classifier.

**This writes new files by default, and that default matters.** The splits in
`data/processed/` are committed via Git LFS precisely so that every reported
metric is pinned to an exact dataset. An earlier in-place run of this script is
why `artifacts/recommender/test_metrics.json` read macro-F1 0.6676 while a
rerun against the committed test set measured 0.6556 - the same checkpoint,
scored on a quietly easier test set.

If you clean, clean the *training* split and leave test alone. Filtering the
test set does not improve a model; it only improves the number you report.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "processed"

MIN_WORDS = 15

# Reviews about the pharmacy, the website, or a drug the writer has not
# actually taken yet. None of them describe a condition.
JUNK_KEYWORDS = [
    "pharmacy", "customer service", "website", "shipping",
    "didn't work", "did not work", "waste of money",
    "i haven't taken this", "just started",
]


def clean_reviews(df: pd.DataFrame, split_name: str) -> pd.DataFrame:
    before = len(df)
    df = df[df["review"].str.split().str.len() >= MIN_WORDS]
    for keyword in JUNK_KEYWORDS:
        df = df[~df["review"].str.lower().str.contains(keyword, na=False)]
    after = len(df)
    print(f"{split_name}: {before:,} -> {after:,} "
          f"(removed {before - after:,}, {1 - after / max(before, 1):.1%})")
    return df


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in-place", action="store_true",
                    help="overwrite the LFS-pinned splits instead of writing "
                         "recommender_<split>_clean.csv")
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"],
                    help="which splits to clean (default: all three)")
    args = ap.parse_args()

    if args.in_place:
        print("!! --in-place rewrites the committed splits. Any metric already "
              "reported against them becomes unreproducible.\n"
              "   `git checkout -- data/processed/` restores them.\n")

    for name in args.splits:
        path = OUT_DIR / f"recommender_{name}.csv"
        if not path.exists():
            print(f"skipping {name}: {path} not found")
            continue

        clean_df = clean_reviews(pd.read_csv(path), name)
        out = path if args.in_place else OUT_DIR / f"recommender_{name}_clean.csv"
        clean_df.to_csv(out, index=False)
        print(f"  -> {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
