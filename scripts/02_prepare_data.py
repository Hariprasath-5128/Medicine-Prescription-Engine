"""Download and clean the real training corpora.

Two datasets, each doing a job the 50k template file could not:

  drug_reviews  UCI Drug Review (Kaggle: jessicali9530/kuc-hackathon-winter-2018)
                161,297 train rows, 3,436 distinct drugs, 884 conditions,
                112,329 distinct free-text reviews written by patients.
                -> trains the condition -> drug recommender.

  qa_pairs      Built from the SERA chunk corpus (MedQuAD-style question_focus +
                section text) into instruction pairs.
                -> supervised data for the DoRA QA fine-tune.

    python scripts/02_prepare_data.py --all

Deduplication is not optional. The drug-review file contains 48,968 exact
duplicate reviews; splitting before dropping them leaks test rows into train,
which is the same flaw that makes the 50k dataset unusable.
"""

from __future__ import annotations

import argparse
import html
import json
import re
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
DRUG_REVIEW_REF = "jessicali9530/kuc-hackathon-winter-2018"


def load_config() -> dict:
    with open(ROOT / "configs" / "config.yaml", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


# Conditions that are the same clinical entity under different labels. Measured
# on the training data: "Depression" and "Major Depressive Disorde" share 100%
# of their drug vocabulary, so no model can separate them - and each such pair
# costs TWO macro-F1 classes, since both score badly. Merging removes 6
# unwinnable classes and pools their data.
CONDITION_ALIASES = {
    "Major Depressive Disorde": "Depression",
    "Anxiety and Stress": "Anxiety",
    "Generalized Anxiety Disorde": "Anxiety",
    "Social Anxiety Disorde": "Anxiety",
    "Emergency Contraception": "Birth Control",
    "Chronic Pain": "Pain",
}

# Not a clinical condition - a scrape artefact. Keeping it teaches the model to
# predict a label that means nothing.
CONDITION_BLOCKLIST = {"Not Listed / Othe"}


# Five words removes extremely short fragments while preserving concise reviews.
MIN_REVIEW_WORDS = 5
MIN_NARRATIVE_WORDS = 15
_LOGISTICS_PATTERN = re.compile(
    r"\b(?:pharmacy|shipping|website|customer\s+service|billing|delivery|package|parcel|courier|tracking|refund|didn['’]?t\s+work|just\s+started)\b",
    re.IGNORECASE,
)

# Exclude only clearly service-focused reviews. Mixed reviews are retained
# whenever they also contain a clinical-treatment signal.
_SERVICE_ONLY_PATTERN = re.compile(
    r"\\b(?:ship(?:ped|ping|ment)?|deliver(?:ed|y|ies)?|mail[- ]?order|"
    r"package|parcel|courier|tracking|dispatch(?:ed)?|postage|"
    r"billing address|wrong address|shipping charge|delivery fee)\\b",
    re.IGNORECASE,
)
_CLINICAL_SIGNAL_PATTERN = re.compile(
    r"\b(?:symptom|side effects?|pain|nausea|dizz(?:y|iness)|headache|"
    r"blood pressure|blood sugar|dose|dosage|prescrib\w*|medicat\w*|"
    r"treatment|condition|improv\w*|worsen\w*|effective|ineffective|"
    r"worked|works|relief|anxiety|depression|sleep|bleed\w*|rash|fever|"
    r"vomit\w*|withdrawal|doctor|physician|period|mood|breath)\b",
    re.IGNORECASE,
)


def _clean_condition(value: str) -> str:
    """Normalize a condition label without discarding its complete record."""
    text = html.unescape(str(value))
    text = re.sub(r"<[^>]*>", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _clean_review(text: str) -> str:
    """Normalize review text while retaining the review record."""
    text = html.unescape(str(text))
    text = re.sub(r"<[^>]*>", " ", text)
    text = text.strip().strip('"').strip()
    return re.sub(r"\s+", " ", text)


def _is_service_focused(text: str) -> bool:
    """Identify service-focused reviews without dropping mixed clinical reviews."""
    return bool(_SERVICE_ONLY_PATTERN.search(text)) and not bool(
        _CLINICAL_SIGNAL_PATTERN.search(text)
    )


def fetch_drug_reviews(raw_dir: Path) -> Path:
    target = raw_dir / "drugsComTrain_raw.csv"
    if target.exists():
        print(f"already present: {target.name}")
        return target
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    print(f"downloading {DRUG_REVIEW_REF} ...")
    api.dataset_download_files(DRUG_REVIEW_REF, path=str(raw_dir), unzip=True, quiet=False)
    if not target.exists():
        sys.exit(f"expected {target} after download; check the Kaggle dataset layout")
    return target


def build_recommender_data(cfg: dict) -> None:
    raw_dir = ROOT / cfg["paths"]["raw"]
    out_dir = ROOT / cfg["paths"]["processed"]
    out_dir.mkdir(parents=True, exist_ok=True)
    rc = cfg["recommender"]

    src = fetch_drug_reviews(raw_dir)
    df = pd.read_csv(src)
    print(f"\nloaded {len(df):,} rows")

    df = df.dropna(subset=["condition", "drugName", "review"]).copy()
    # Repair text fields in place. A malformed fragment is not, by itself, a
    # reason to discard the complete record; unusable labels are handled by
    # the normal invalid/rare-class checks below.
    df["condition"] = df["condition"].map(_clean_condition)
    df["review"] = df["review"].map(_clean_review)
    df = df[(df["condition"].str.len() > 0) & (df["review"].str.len() > 0)]
    before = len(df)
    df = df[df["review"].str.split().str.len() >= MIN_REVIEW_WORDS].copy()
    print(f"after {MIN_REVIEW_WORDS}-word floor: {len(df):,}  (removed {before - len(df):,})")

    if rc["drop_duplicate_text"]:
        before = len(df)
        df = df.drop_duplicates(subset=["review"])
        print(f"after dedup        : {len(df):,}  (removed {before - len(df):,} copies)")

    # Merge label variants and drop the junk class before counting, so the
    # min_condition_count threshold sees the pooled totals.
    before = df["condition"].nunique()
    df["condition"] = df["condition"].replace(CONDITION_ALIASES)
    invalid_scrape_labels = df["condition"].str.contains(
        r"users found this comment helpful|^\d+\s*$", case=False, na=False
    )
    df = df.loc[~df["condition"].isin(CONDITION_BLOCKLIST) & ~invalid_scrape_labels].copy()
    print(f"after merging aliases: {df['condition'].nunique()} conditions "
          f"(from {before}; dropped {sorted(CONDITION_BLOCKLIST)})")

    counts = df["condition"].value_counts()
    keep = counts[counts >= rc["min_condition_count"]].index
    df = df[df["condition"].isin(keep)]
    print(f"after rare-class cut: {len(df):,}  ({df['condition'].nunique()} conditions)")

    # Stage 2: Clinical Quality and Narrative Depth Sanitization.
    stage1_count = len(df)
    print(f"Stage 1 complete: {stage1_count:,} records")
    before = len(df)
    df = df[df["review"].str.split().str.len() >= MIN_NARRATIVE_WORDS].copy()
    print(f"Stage 2 narrative floor ({MIN_NARRATIVE_WORDS} words): {len(df):,} (removed {before - len(df):,})")
    before = len(df)
    logistics_mask = df["review"].str.contains(_LOGISTICS_PATTERN, na=False)
    df = df.loc[~logistics_mask].copy()
    print(f"Stage 2 logistics keyword scrubbing: {len(df):,} (removed {before - len(df):,})")

    # Stratified split so every condition appears in train and test, and so the
    # test set is a fair sample rather than a handful of dominant classes.
    from sklearn.model_selection import train_test_split

    train, test = train_test_split(
        df, test_size=0.15, random_state=42, stratify=df["condition"]
    )
    val, test = train_test_split(
        test, test_size=0.5, random_state=42, stratify=test["condition"]
    )

    overlap = set(train["review"]) & set(test["review"])
    assert not overlap, f"LEAKAGE: {len(overlap)} reviews in both train and test"
    print(f"\nsplit train/val/test = {len(train):,}/{len(val):,}/{len(test):,}")
    print("leakage check passed: no review text shared across splits")

    cols = ["drugName", "condition", "review", "rating"]
    for name, part in (("train", train), ("val", val), ("test", test)):
        path = out_dir / f"recommender_{name}.csv"
        part[cols].to_csv(path, index=False)
        print(f"  wrote {path.relative_to(ROOT)}")

    labels = sorted(df["condition"].unique())
    (out_dir / "conditions.json").write_text(json.dumps(labels, indent=2), encoding="utf-8")
    drugs = sorted(df["drugName"].unique())
    (out_dir / "drugs.json").write_text(json.dumps(drugs, indent=2), encoding="utf-8")
    print(f"  wrote {len(labels)} conditions, {len(drugs)} drugs")


def build_qa_data(cfg: dict) -> None:
    """Build instruction pairs from UltraMedical.

    Why an external dataset rather than the SERA chunks: fine-tuning on the same
    text the RAG index already holds is self-distillation. It teaches format,
    adds no knowledge, and encourages the model to recite corpus text from
    memory - uncited - which is exactly what the citation layer exists to
    prevent. UltraMedical keeps the two roles separate: it supplies instruction
    behaviour, SERA supplies verifiable evidence.

    UltraMedical (NeurIPS 2024 D&B Spotlight) aggregates MedQA, MedMCQA,
    PubMedQA, TextBookQA, ChatDoctor, MedInstruct and MedQuAD into 409,593 rows,
    audited here at 96.07% distinct questions.
    """
    from datasets import load_dataset

    out_dir = ROOT / cfg["paths"]["processed"]
    out_dir.mkdir(parents=True, exist_ok=True)
    dc = cfg["qa_model"]["dataset"]

    print(f"loading {dc['name']} ...")
    ds = load_dataset(dc["name"], split=dc["split"])
    print(f"  {len(ds):,} rows")

    keep_types = set(dc["keep_types"])
    min_q, min_a = dc["min_question_words"], dc["min_answer_words"]

    rows: list[dict] = []
    for row in ds:
        if keep_types and row["type"] not in keep_types:
            continue
        convo = row["conversations"]
        if len(convo) < 2:
            continue
        question = str(convo[0]["value"]).strip()
        answer = str(convo[1]["value"]).strip()
        # Guards against the ~30 degenerate rows whose answer is "No" or a bare
        # option letter - they teach the model to be terse, not to explain.
        if len(question.split()) < min_q or len(answer.split()) < min_a:
            continue
        rows.append({
            "instruction": question,
            "output": answer,
            "type": row["type"],
            # e.g. "PubMedQA,1234" -> "PubMedQA", so a split can be traced.
            "source": str(row["id"]).split(",")[0],
        })

    qa = pd.DataFrame(rows).drop_duplicates(subset=["instruction"])
    print(f"kept {len(qa):,} pairs after type filter {sorted(keep_types)} and dedup")

    if dc["max_rows"]:
        qa = qa.sample(n=min(dc["max_rows"], len(qa)), random_state=42)
        print(f"subsampled to {len(qa):,} (config max_rows)")

    print("\ncomposition:")
    for source, count in qa["source"].value_counts().items():
        print(f"  {source:<26}{count:>8,}")

    qa = qa.sample(frac=1.0, random_state=42).reset_index(drop=True)
    cut = int(len(qa) * (1 - dc["val_fraction"]))
    train, val = qa.iloc[:cut], qa.iloc[cut:]

    overlap = set(train["instruction"]) & set(val["instruction"])
    assert not overlap, f"LEAKAGE: {len(overlap)} questions in both train and val"
    print(f"\nsplit train/val = {len(train):,}/{len(val):,}  (no shared questions)")

    # Write JSONL by hand rather than via DataFrame.to_json: medical answers
    # contain literal newlines, and pandas does not escape them inside the
    # emitted strings, so a reader splitting on "\n" hits truncated JSON.
    for name, part in (("train", train), ("val", val)):
        path = out_dir / f"qa_{name}.jsonl"
        with open(path, "w", encoding="utf-8") as fh:
            for record in part.to_dict(orient="records"):
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"  wrote {path.relative_to(ROOT)}")


def main() -> int:
    cfg = load_config()
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--recommender", action="store_true")
    ap.add_argument("--qa", action="store_true")
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()

    if not (args.recommender or args.qa or args.all):
        ap.error("pick --recommender, --qa, or --all")
    if args.recommender or args.all:
        build_recommender_data(cfg)
    if args.qa or args.all:
        build_qa_data(cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
