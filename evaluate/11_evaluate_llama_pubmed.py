"""Evaluate the QDoRA-merged Llama-3-8B on PubMedQA (5 000 queries).

Metrics computed
----------------
  Accuracy          -- yes/no/maybe classification accuracy  (kept from original snippet)
  Macro-F1          -- sklearn macro-F1 over {yes, no, maybe}
  BERTScore-F1      -- microsoft/deberta-large-mnli, rescaled
  ROUGE-1 / 2 / L  -- rouge_score library
  Mean NLL          -- per-token cross-entropy loss (= mean_nll = cross_entropy_loss)

Usage
-----
    # full run against merged model (default)
    python evaluate/11_evaluate_llama_pubmed.py

    # run against raw base model (no adapter)
    python evaluate/11_evaluate_llama_pubmed.py --model base

    # quick smoke-test with 50 samples
    python evaluate/11_evaluate_llama_pubmed.py --limit 50

Output
------
    evaluate/results/pubmedqa_eval_results.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

ARTIFACTS   = ROOT / "artifacts"
RESULTS = ROOT / "evaluate" / "results"
OUT_PATH    = RESULTS / "pubmedqa_eval_results.json"
MERGED_DIR  = ARTIFACTS / "qa-merged"
BASE_DIR    = ARTIFACTS / "base_model_bin"
ADAPTER_DIR = ARTIFACTS / "qa-dora"

# ── Dummy kbench (keeps accuracy snippet intact) ───────────────────────────
class DummyKBench:
    def task(self, name, description):
        def decorator(func):
            return func
        return decorator
    class assertions:
        @staticmethod
        def assert_true(condition, expectation):
            if not condition:
                print(f"  FAILED: {expectation}")

kbench = DummyKBench()


# ──────────────────────────────────────────────────────────────────────────────
# LLM wrapper — bridges llm.prompt() to the loaded HuggingFace model
# ──────────────────────────────────────────────────────────────────────────────

class LLMWrapper:
    def __init__(self, model, tokenizer, max_new_tokens: int = 64):
        self.model = model
        self.tokenizer = tokenizer
        self.max_new_tokens = max_new_tokens

    def prompt(self, text: str) -> str:
        import torch
        enc = self.tokenizer(
            text, return_tensors="pt",
            truncation=True, max_length=1024,
            add_special_tokens=False,
        ).to(self.model.device)
        with torch.no_grad():
            out = self.model.generate(
                **enc,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        return self.tokenizer.decode(
            out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True
        ).strip()


# ──────────────────────────────────────────────────────────────────────────────
# ① ACCURACY — original pubmedqa_test snippet (kept verbatim)
# ──────────────────────────────────────────────────────────────────────────────
# NOTE: test_ground_truth and ori_pqal are injected into this scope
# by main() before the function is called.
test_ground_truth: pd.DataFrame
ori_pqal: pd.DataFrame

@kbench.task(
    name="PubMedQA Benchmark",
    description="""PubMedQA (arXiv:1909.06146, EMNLP 2019) by Jin et al. evaluates LLMs 
on yes/no/maybe biomedical question answering using PubMed abstracts as context. 
1,000 expert-annotated examples. BioBERT baseline: 68.1% (human: 78%)."""
)
def pubmedqa_test(llm):

    # Ground Truth in passendes Format bringen
    ground_truth = test_ground_truth.copy()
    ground_truth.columns = ['answer']           # Spalte umbenennen
    ground_truth.index.name = 'pubmed_id'
    ground_truth = ground_truth.reset_index()
    ground_truth['answer'] = ground_truth['answer'].str.lower()

    # Nur Test-Beispiele aus ori_pqal behalten, die eine Ground Truth haben
    test_ids = set(ground_truth['pubmed_id'].astype(str))

    df_test = ori_pqal.copy()
    df_test = df_test[df_test.index.astype(str).isin(test_ids)].copy()
    df_test = df_test.reset_index()
    df_test = df_test.rename(columns={'index': 'pubmed_id'})

    # === NUR KLEINES SUBSET ===
    df_test = df_test.head(100).copy()   # <- Hier wird das Subset begrenzt

    print(f"Loaded {len(df_test)} test samples with ground truth.")

    correct = 0
    total = 0
    results = []

    for _, row in df_test.iterrows():
        pubid = str(row['pubmed_id'])
        question = row['QUESTION']
        contexts = row['CONTEXTS'] if isinstance(row['CONTEXTS'], list) else []
        context_text = " ".join(contexts)

        # Ground Truth holen
        gold_label = ground_truth[ground_truth['pubmed_id'].astype(str) == pubid]['answer'].iloc[0]

        prompt = f"""You are a biomedical expert. Answer the following research question based ONLY on the provided context.
Answer with exactly one word: YES, NO, or MAYBE.

Question: {question}

Context: {context_text[:1800]}...

Answer:"""

        response = llm.prompt(prompt)
        response_clean = response.strip().lower()

        # Vorhersage extrahieren
        if "yes" in response_clean:
            pred = "yes"
        elif "no" in response_clean:
            pred = "no"
        elif "maybe" in response_clean:
            pred = "maybe"
        else:
            pred = "unknown"

        is_correct = pred == gold_label

        if is_correct:
            correct += 1
        total += 1

        results.append({
            "pubmed_id": pubid,
            "question": question[:120],
            "gold": gold_label,
            "pred": pred,
            "correct": is_correct
        })

        # Kaggle Benchmark Assertion
        kbench.assertions.assert_true(
            is_correct,
            expectation=f"PubMedQA {pubid} -> Expected '{gold_label}', got '{pred}'"
        )

    # Ergebnis
    accuracy = (correct / total * 100) if total > 0 else 0
    print(f"\n✅ PubMedQA Accuracy: {accuracy:.2f}% ({correct}/{total})")

    return accuracy


# ──────────────────────────────────────────────────────────────────────────────
# ② FULL METRICS — over 5 000 queries from qa_test_clean.jsonl
# ──────────────────────────────────────────────────────────────────────────────

def _extract_ynm(text: str) -> str | None:
    t = text.strip().lower()
    for label in ("yes", "no", "maybe"):
        if label in t:
            return label
    return None


def _compute_rouge(pred: str, ref: str) -> dict:
    from rouge_score import rouge_scorer
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=False)
    scores = scorer.score(ref, pred)
    return {k: round(scores[k].fmeasure, 4) for k in scores}


def _compute_nll(model, tok, prompt: str, reference: str, max_len: int) -> float | None:
    import torch
    combined = prompt + reference
    enc = tok(combined, return_tensors="pt", add_special_tokens=False,
               truncation=True, max_length=max_len).to(model.device)
    prompt_ids = tok(prompt, return_tensors="pt",
                     add_special_tokens=False).input_ids
    if prompt_ids.shape[1] >= enc["input_ids"].shape[1]:
        return None
    labels = enc["input_ids"].clone()
    labels[0, :prompt_ids.shape[1]] = -100
    with torch.no_grad():
        out = model(**enc, labels=labels)
    return round(float(out.loss.item()), 4)


def evaluate_full_metrics(model, tokenizer, rows: list[dict],
                           limit: int, device: str) -> dict:
    """Compute all metrics over `limit` rows from qa_test_clean.jsonl."""
    from sklearn.metrics import f1_score

    rows = rows[:limit]
    print(f"\n  Running full-metric evaluation on {len(rows)} rows …")

    gold_labels, pred_labels = [], []
    r1_list, r2_list, rL_list = [], [], []
    nll_list = []
    preds_text, refs_text = [], []

    max_len = 1024

    for i, row in enumerate(rows):
        if (i + 1) % 200 == 0:
            print(f"    [{i+1}/{len(rows)}] …")

        instruction = row["instruction"]
        reference   = row["output"]

        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": instruction}],
            tokenize=False, add_generation_prompt=True,
        )

        import torch
        enc = tokenizer(prompt, return_tensors="pt", add_special_tokens=False,
                        truncation=True, max_length=max_len - 128).to(device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=256, do_sample=False,
                                 pad_token_id=tokenizer.pad_token_id)
        generated = tokenizer.decode(
            out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True
        ).strip()

        # Classification labels (only for yes/no/maybe rows)
        gold = _extract_ynm(reference)
        if gold is not None:
            gold_labels.append(gold)
            pred_labels.append(_extract_ynm(generated) or "unknown")

        # ROUGE
        rouge = _compute_rouge(generated, reference)
        r1_list.append(rouge["rouge1"])
        r2_list.append(rouge["rouge2"])
        rL_list.append(rouge["rougeL"])

        # NLL
        nll = _compute_nll(model, tokenizer, prompt, reference, max_len)
        if nll is not None:
            nll_list.append(nll)

        preds_text.append(generated)
        refs_text.append(reference)

    # BERTScore
    print("  Computing BERTScore …")
    from bert_score import score as _bs
    _, _, F = _bs(
        preds_text, refs_text,
        model_type="microsoft/deberta-large-mnli",
        lang="en", rescale_with_baseline=True,
        device=device, batch_size=16, verbose=False,
    )
    bert_f1_list = [round(float(f), 4) for f in F]

    def _m(lst): return round(float(np.mean(lst)), 4) if lst else 0.0

    def _acc(g, p):
        if not g: return 0.0
        return round(sum(gi == pi for gi, pi in zip(g, p)) / len(g), 4)

    def _f1(g, p):
        if not g: return 0.0
        labels = sorted(set(g))
        return round(float(f1_score(g, p, labels=labels,
                                    average="macro", zero_division=0)), 4)

    mean_nll = _m(nll_list)

    return {
        "n_queries":          len(rows),
        "n_classified":       len(gold_labels),
        "accuracy":           _acc(gold_labels, pred_labels),
        "f1_macro":           _f1(gold_labels, pred_labels),
        "bert_f1":            _m(bert_f1_list),
        "rouge1":             _m(r1_list),
        "rouge2":             _m(r2_list),
        "rougeL":             _m(rL_list),
        "mean_nll":           mean_nll,
        "cross_entropy_loss": mean_nll,
    }


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model",  choices=["merged", "base"], default="merged",
                    help="merged = QDoRA merged; base = raw Llama-3-8B (default: merged)")
    ap.add_argument("--limit",  type=int, default=5000,
                    help="Max rows to evaluate for full metrics (default: 5000)")
    ap.add_argument("--out",    default=str(OUT_PATH),
                    help="Output JSON path")
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n{'='*60}")
    print(f"  PubMedQA Full Evaluation — {args.model.upper()} model")
    print(f"  Device : {device}")
    print(f"  Limit  : {args.limit} queries")
    print(f"{'='*60}\n")

    # ── Load model ──────────────────────────────────────────────────────────
    model_dir = MERGED_DIR if args.model == "merged" else BASE_DIR
    if not model_dir.exists():
        sys.exit(f"Model directory not found: {model_dir}")

    print(f"  Loading model from {model_dir.name} …")
    quant_cfg = None
    if device == "cuda":
        quant_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )

    load_kwargs: dict = {}
    if quant_cfg:
        load_kwargs["quantization_config"] = quant_cfg
        load_kwargs["device_map"] = {"": 0}
    else:
        load_kwargs["torch_dtype"] = torch.float32

    model = AutoModelForCausalLM.from_pretrained(str(model_dir), **load_kwargs)
    model.eval()
    model.config.use_cache = True

    tok_dir = MERGED_DIR if args.model == "merged" else (
        ADAPTER_DIR if ADAPTER_DIR.exists() else BASE_DIR
    )
    tokenizer = AutoTokenizer.from_pretrained(str(tok_dir))
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # ── Load QA test rows ───────────────────────────────────────────────────
    qa_test_path = ROOT / "data/processed/qa_test_clean.jsonl"
    if not qa_test_path.exists():
        sys.exit(f"QA test set not found: {qa_test_path}\n"
                 "Run: python scripts/09_build_qa_testset.py")
    rows = [json.loads(l) for l in
            qa_test_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"  Loaded {len(rows):,} rows from {qa_test_path.name}")

    # ── Load PubMedQA dataframes for accuracy snippet ───────────────────────
    # test_ground_truth: DataFrame with pubmed_id index and one answer column
    # ori_pqal:          DataFrame with pubmed_id index and QUESTION, CONTEXTS columns
    # We derive both from the PubMedQA rows in qa_test_clean.jsonl
    pubmedqa_rows = [r for r in rows if r.get("source") == "PubMedQA"]
    print(f"  PubMedQA rows available for accuracy snippet: {len(pubmedqa_rows)}")

    # Build ori_pqal-like DataFrame from the JSONL
    # instruction contains "Context: …\nDo …?\nA. …\nB. …\nC. …"
    # output contains the answer text ending in "So, the answer is X."
    import re

    def _parse_ynm_from_output(text: str) -> str | None:
        m = re.search(r"the answer is\s+([A-C])", text, re.I)
        if not m:
            return None
        letter = m.group(1).upper()
        # also check direct yes/no/maybe in text as fallback
        t = text.lower()
        if "yes" in t:   return "yes"
        if "no" in t:    return "no"
        if "maybe" in t: return "maybe"
        return None

    # Construct minimal DataFrames matching what pubmedqa_test() expects
    records = []
    gt_records = []
    for idx, r in enumerate(pubmedqa_rows):
        pubid = str(idx + 1)   # synthetic id since JSONL has no pubmed_id
        answer = _parse_ynm_from_output(r.get("output", ""))
        if answer is None:
            continue
        # Extract question and context from instruction
        instruction = r.get("instruction", "")
        # Question is usually after the last "Context:" block
        q_match = re.search(r"(Do |Does |Is |Are |Was |Can |Could |Has |Have )(.+?\?)", instruction, re.S)
        question = q_match.group(0).strip() if q_match else instruction[:200]
        contexts = re.findall(r"Context:(.*?)(?=Context:|$)", instruction, re.S)
        contexts = [c.strip() for c in contexts if c.strip()]

        records.append({"pubmed_id": pubid, "QUESTION": question, "CONTEXTS": contexts})
        gt_records.append({"pubmed_id": pubid, "answer": answer})

    # Inject into module scope so pubmedqa_test() can see them
    global test_ground_truth, ori_pqal
    gt_df = pd.DataFrame(gt_records).set_index("pubmed_id")[["answer"]]
    ori_df = pd.DataFrame(records).set_index("pubmed_id")
    test_ground_truth = gt_df
    ori_pqal = ori_df

    # ── ① Run accuracy snippet (pubmedqa_test) ──────────────────────────────
    print(f"\n{'─'*60}")
    print("  ① Running pubmedqa_test() accuracy snippet …")
    print(f"{'─'*60}")
    llm_wrapper = LLMWrapper(model, tokenizer, max_new_tokens=64)
    accuracy_pct = pubmedqa_test(llm_wrapper)

    # ── ② Run full metrics over 5k rows ────────────────────────────────────
    print(f"\n{'─'*60}")
    print("  ② Running full metric evaluation (ROUGE / BERTScore / NLL) …")
    print(f"{'─'*60}")
    full_metrics = evaluate_full_metrics(
        model, tokenizer, rows,
        limit=args.limit, device=device,
    )

    # ── Assemble result JSON ────────────────────────────────────────────────
    result = {
        "model": "QDoRA (Llama-3-8B + DoRA merged)" if args.model == "merged"
                 else "Llama-3-8B (no adapter)",
        "model_dir": str(model_dir.name),
        "eval_set": str(qa_test_path.name),
        "pubmedqa_accuracy_snippet": {
            "accuracy_pct":   round(accuracy_pct, 2),
            "accuracy":       round(accuracy_pct / 100, 4),
            "note":           "100-sample subset via pubmedqa_test() kbench snippet"
        },
        "full_metrics_5k": full_metrics,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    SEP = "=" * 60
    print(f"\n{SEP}")
    print(f"  Output → {out_path.relative_to(ROOT)}")
    print(f"  Accuracy (snippet) : {accuracy_pct:.2f}%")
    print(f"  Accuracy (5k)      : {full_metrics['accuracy']:.4f}")
    print(f"  Macro-F1 (5k)      : {full_metrics['f1_macro']:.4f}")
    print(f"  BERTScore-F1 (5k)  : {full_metrics['bert_f1']:.4f}")
    print(f"  ROUGE-1  (5k)      : {full_metrics['rouge1']:.4f}")
    print(f"  Mean NLL (5k)      : {full_metrics['mean_nll']:.4f}")
    print(f"{SEP}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
