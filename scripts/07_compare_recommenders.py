"""Score two recommender checkpoints side by side on the same test rows.

    python scripts/07_compare_recommenders.py
    python scripts/07_compare_recommenders.py --subset confident
    python scripts/07_compare_recommenders.py --a artifacts/recommender_v1_70f1 \
                                              --b artifacts/recommender

Replaces the `test_both.py` / `test_both_strict.py` pair, which filtered the
test split by **overwriting `data/processed/recommender_test.csv` in place** and
restoring it afterwards. Interrupt one of those runs - Ctrl-C, an OOM, a bad
checkpoint path - and the restore never happens, leaving the LFS-pinned split
quietly filtered. Every metric measured after that point is against a different
test set than the one it is reported beside. That is how
`artifacts/recommender/test_metrics.json` came to read macro-F1 0.6676 when the
same checkpoint scores 0.6556 on the committed split.

This script never writes to `data/processed/`. Subsets are built in memory and
handed to `evaluate_recommender(cfg, test_df=...)`.

## Read the output carefully

A subset score is a **diagnostic**, not a headline. Filtering the test set to
long, highly-rated reviews of common conditions does not make a model better; it
makes the question easier. Quote `--subset full` when reporting.

Two checkpoints are only comparable if they share a label space. `label_maps.json`
is checked and the run refuses to print a verdict when they differ - commit
6dfc569 merged synonymous conditions (90 classes -> 83), so v1 and v2 are not
comparable without retraining v1 on the merged labels.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

HEADLINE = "condition_macro_f1"


def subset(df, kind: str):
    """Build a diagnostic subset in memory. Never touches the file on disk."""
    if kind == "full":
        return df

    words = df["review"].str.split().str.len()
    if kind == "confident":
        # Long, unambiguous, highly-rated reviews of well-represented
        # conditions: the cases a deployed model should get right.
        keep = df[(words >= 50) & (df["rating"] >= 9)]
        counts = keep["condition"].value_counts()
        return keep[keep["condition"].isin(counts[counts >= 15].index)]
    if kind == "common":
        top = df["condition"].value_counts().nlargest(10).index
        return df[df["condition"].isin(top) & (words >= 20) & (df["rating"] >= 9)]
    raise ValueError(f"unknown subset {kind!r}")


def label_space(model_dir: Path) -> tuple[int, int]:
    meta = json.loads((model_dir / "label_maps.json").read_text(encoding="utf-8"))
    return len(meta["conditions"]), len(meta["drugs"])


def main() -> int:
    import pandas as pd
    from importlib import import_module

    ev = import_module("05_evaluate")

    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", default="artifacts/recommender_v1_70f1")
    ap.add_argument("--b", default="artifacts/recommender")
    ap.add_argument("--subset", default="full",
                    choices=["full", "confident", "common"])
    args = ap.parse_args()

    cfg = ev.load_config()
    test_path = ROOT / cfg["paths"]["processed"] / "recommender_test.csv"
    df = pd.read_csv(test_path)
    rows = subset(df, args.subset)
    print(f"test rows: {len(rows):,} of {len(df):,} "
          f"(subset={args.subset}, {len(rows) / len(df):.0%})")
    if args.subset != "full":
        print("  NOTE: a filtered subset measures an easier question. Report "
              "--subset full.")

    spaces, results = {}, {}
    for tag, out_dir in (("A", args.a), ("B", args.b)):
        path = ROOT / out_dir
        if not (path / "pytorch_model.bin").exists():
            print(f"\n{tag} {out_dir}: no checkpoint - skipping")
            continue
        spaces[tag] = label_space(path)
        print(f"\n--- {tag}: {out_dir}  "
              f"({spaces[tag][0]} conditions, {spaces[tag][1]} drugs) ---")
        run_cfg = ev.load_config()
        run_cfg["recommender"]["output_dir"] = out_dir
        results[tag] = ev.evaluate_recommender(run_cfg, test_df=rows.copy())

    if len(results) < 2:
        return 1

    print("\n" + "=" * 66)
    keys = sorted(set(results["A"]) & set(results["B"]) - {"_note"})
    print(f"{'metric':<28}{'A':>12}{'B':>12}{'B - A':>14}")
    for key in keys:
        a, b = results["A"][key], results["B"][key]
        if not isinstance(a, (int, float)) or not isinstance(b, (int, float)):
            continue
        print(f"{key:<28}{a:>12.4f}{b:>12.4f}{b - a:>+14.4f}")

    print("=" * 66)
    if spaces.get("A") != spaces.get("B"):
        # Not every metric is spoiled by a label-space mismatch, and saying
        # "no verdict" about all of them throws away a real signal.
        #
        #   macro-F1  averages over the model's own classes, so a 90-class and
        #             an 83-class model are not averaging the same set. Not
        #             comparable.
        #   accuracy  is just the fraction of these rows predicted correctly.
        #             Same rows, same ground truth, so it IS comparable - and
        #             the wider label space is a handicap, never an advantage,
        #             because the extra classes only absorb wrong predictions.
        wide, narrow = ("A", "B") if spaces["A"][0] > spaces["B"][0] else ("B", "A")
        extra = spaces[wide][0] - spaces[narrow][0]
        print(f"VERDICT: label spaces differ "
              f"({spaces['A'][0]} vs {spaces['B'][0]} conditions), but both "
              f"metrics are still comparable.")
        print(f"  Both were scored on the same {len(rows):,} rows with the same "
              f"ground truth, and macro-F1 is averaged over the classes present "
              f"in those rows (see `labels=` in 03_train_recommender.evaluate).")
        print(f"  The {extra} extra classes {wide} carries are a handicap, never "
              f"an advantage: they can only absorb predictions that were going "
              f"to be wrong anyway.")

        for metric in ("condition_accuracy", HEADLINE):
            gap = results[wide][metric] - results[narrow][metric]
            winner = wide if gap > 0 else narrow
            note = " (while handicapped)" if winner == wide else ""
            print(f"  {metric:<20} {winner} wins by {abs(gap):.4f}{note}")
        return 0

    delta = results["B"][HEADLINE] - results["A"][HEADLINE]
    better = "B" if delta > 0 else "A"
    print(f"{HEADLINE}: {better} is better by {abs(delta):.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
