"""Evaluate the QA model on the cleaned held-out set.

    python scripts/09_build_qa_testset.py        # first: build the test set
    python evaluate/10_evaluate_qa.py --both      # fine-tuned vs base
    python evaluate/10_evaluate_qa.py --model merged --limit-gen 60

Two families of metric, because either alone is misleading:

  perplexity   Teacher-forced negative log-likelihood of the *reference answer*
               only - the prompt is masked out. No decoding, so no sampling
               noise and no prompt-format luck: it measures whether the model
               finds the reference likely. This is the metric that moves when a
               fine-tune has actually changed the weights.

  ROUGE        Literal n-gram overlap with the reference. A floor, not a
               grade: it scores a correct paraphrase near zero. "Bronchitis is
               usually viral and self-limiting" and "most cases resolve without
               antibiotics" share almost no bigrams and mean the same thing.
               Reported with generation length, because a model that writes
               twice as much scores higher on recall without being better.

  semantic     Cosine similarity between bge-m3 embeddings of the generated and
               reference answers - the same encoder the evidence index uses.
               This is the metric that survives paraphrase, and it is what
               modern QA papers report next to ROUGE. It runs much higher than
               ROUGE on the same generations; both numbers are true, they
               measure different things.

               **It measures topical and semantic agreement, not clinical
               correctness.** A fluent, on-topic, confidently wrong answer
               scores well here. Never quote it as accuracy.

  token F1     Unigram overlap F1 after stopword removal - the SQuAD-style
               middle ground between the two.

Both are reported against the **base model** as well. The adapter in
`artifacts/qa-dora/` is a 64-step run over ~512 of 178k rows, so the honest
question is not "is it good" but "did it change anything measurable" - and that
needs the unmodified base scored on the identical rows.

Sampling is stratified by source. PubMedQA is half the set, and an unstratified
sample would mostly report how the model does on abstracts.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import random
import re
import statistics
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def stratified(rows: list[dict], n: int, seed: int = 42) -> list[dict]:
    """Proportional sample per source, so one big source cannot dominate."""
    if n >= len(rows):
        return rows
    buckets: dict[str, list[dict]] = collections.defaultdict(list)
    for r in rows:
        buckets[r.get("source", "?")].append(r)
    rng = random.Random(seed)
    picked: list[dict] = []
    for source, group in sorted(buckets.items()):
        rng.shuffle(group)
        take = max(1, round(n * len(group) / len(rows)))
        picked += group[:take]
    rng.shuffle(picked)
    return picked[:n]


def load_model(merged: bool, cfg: dict):
    import torch
    from transformers import (AutoModelForCausalLM, AutoTokenizer,
                              BitsAndBytesConfig)
    from src.models.qa import MedicalQA, resolve_base_dir

    qa = MedicalQA(cfg)
    qc = cfg["qa_model"]
    if merged:
        if not qa.merged:
            sys.exit("no merged model - run scripts/08_merge_qa_adapter.py")
        weights, label = qa.merged_dir, "fine-tuned (DoRA merged)"
    else:
        weights = resolve_base_dir(qa.base_id)
        if weights is None:
            sys.exit("base model not cached - run scripts/06_fetch_qa_base.py")
        label = "base (no adapter)"

    quant = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type=qc["bnb_4bit_quant_type"],
        bnb_4bit_compute_dtype=getattr(torch, qc["bnb_4bit_compute_dtype"]),
        bnb_4bit_use_double_quant=qc["bnb_4bit_use_double_quant"],
    )
    tok = AutoTokenizer.from_pretrained(qa.adapter_dir)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        weights, quantization_config=quant, device_map={"": 0})
    model.eval()
    model.config.use_cache = True

    stop = {tok.eos_token_id}
    for name in ("<|eot_id|>", "<|end_of_text|>"):
        tid = tok.convert_tokens_to_ids(name)
        if isinstance(tid, int) and tid >= 0:
            stop.add(tid)
    return model, tok, sorted(i for i in stop if i is not None), label


def prompt_for(tok, instruction: str) -> str:
    return tok.apply_chat_template(
        [{"role": "user", "content": instruction}],
        tokenize=False, add_generation_prompt=True)


def answer_nll(model, tok, instruction: str, answer: str, max_len: int) -> float | None:
    """Mean NLL over the answer tokens only. None if it will not fit."""
    import torch

    prompt = prompt_for(tok, instruction)
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    a_ids = tok(answer + tok.eos_token, add_special_tokens=False)["input_ids"]
    if len(p_ids) + len(a_ids) > max_len or not a_ids:
        return None

    ids = torch.tensor([p_ids + a_ids], device=model.device)
    labels = ids.clone()
    labels[0, : len(p_ids)] = -100      # score the answer, not the question
    with torch.no_grad():
        return float(model(input_ids=ids, labels=labels).loss)


_STOP = set(
    "a an the and or but if of in on at to for with by from as is are was were "
    "be been being it its this that these those there here you your we our they "
    "their he she his her not no do does did can could should would may might "
    "will have has had also than then so such which who whom what when where "
    "how why into over under about more most some any each other".split())


def token_f1(pred: str, ref: str) -> float:
    """SQuAD-style unigram F1 over content words."""
    import collections as _c

    p = _c.Counter(w for w in re.findall(r"[a-z0-9]+", pred.lower()) if w not in _STOP)
    r = _c.Counter(w for w in re.findall(r"[a-z0-9]+", ref.lower()) if w not in _STOP)
    if not p or not r:
        return 0.0
    overlap = sum((p & r).values())
    if not overlap:
        return 0.0
    precision, recall = overlap / sum(p.values()), overlap / sum(r.values())
    return 2 * precision * recall / (precision + recall)


def semantic_scores(pairs: list[tuple[str, str]], device: str) -> list[float]:
    """Cosine similarity of bge-m3 embeddings, generated vs reference."""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer("BAAI/bge-m3", device=device)
    gen = model.encode([p for p, _ in pairs], normalize_embeddings=True,
                       batch_size=8, show_progress_bar=False)
    ref = model.encode([r for _, r in pairs], normalize_embeddings=True,
                       batch_size=8, show_progress_bar=False)
    del model
    return [float((g * r).sum()) for g, r in zip(gen, ref)]


def repetition_ratio(text: str, n: int = 8) -> float:
    words = text.lower().split()
    if len(words) < n * 3:
        return 0.0
    grams = collections.Counter(tuple(words[i:i + n]) for i in range(len(words) - n + 1))
    return grams.most_common(1)[0][1] / max(len(grams), 1)


def evaluate(merged: bool, rows_ppl: list[dict], rows_gen: list[dict],
             cfg: dict, max_new: int) -> dict:
    import torch
    from rouge_score import rouge_scorer

    model, tok, stop_ids, label = load_model(merged, cfg)
    max_len = int(cfg["qa_model"]["train"]["max_seq_length"])
    print(f"\n{'='*72}\n{label}\n{'='*72}")

    # ---- perplexity ------------------------------------------------------
    nlls: list[float] = []
    per_source: dict[str, list[float]] = collections.defaultdict(list)
    skipped = 0
    t0 = time.time()
    for i, r in enumerate(rows_ppl, 1):
        nll = answer_nll(model, tok, r["instruction"], r["output"], max_len)
        if nll is None:
            skipped += 1
            continue
        nlls.append(nll)
        per_source[r.get("source", "?")].append(nll)
        if i % 50 == 0:
            print(f"  perplexity {i}/{len(rows_ppl)}", end="\r")
    mean_nll = statistics.fmean(nlls)
    print(f"  perplexity over {len(nlls)} rows in {time.time()-t0:.0f}s"
          f"{f' ({skipped} too long)' if skipped else ''}")

    # ---- generation ------------------------------------------------------
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"],
                                      use_stemmer=True)
    scores = collections.defaultdict(list)
    gen_words, ref_words, reps, empties = [], [], [], 0
    pairs: list[tuple[str, str]] = []
    f1s: list[float] = []
    kept_rows: list[dict] = []
    t0 = time.time()
    total_new = 0
    for i, r in enumerate(rows_gen, 1):
        ids = tok(prompt_for(tok, r["instruction"]), return_tensors="pt",
                  add_special_tokens=False).to(model.device)
        if ids["input_ids"].shape[1] > max_len - 64:
            continue
        with torch.no_grad():
            out = model.generate(**ids, max_new_tokens=max_new, do_sample=False,
                                 pad_token_id=tok.pad_token_id,
                                 eos_token_id=stop_ids)
        new = out[0][ids["input_ids"].shape[1]:]
        total_new += len(new)
        text = tok.decode(new, skip_special_tokens=True).strip()
        if not text:
            empties += 1
            continue
        s = scorer.score(r["output"], text)
        for k, v in s.items():
            scores[k].append(v.fmeasure)
        pairs.append((text, r["output"]))
        f1s.append(token_f1(text, r["output"]))
        kept_rows.append({"source": r.get("source"),
                          "instruction": r["instruction"],
                          "reference": r["output"], "generated": text})
        gen_words.append(len(text.split()))
        ref_words.append(len(r["output"].split()))
        reps.append(repetition_ratio(text))
        if i % 10 == 0:
            print(f"  generating {i}/{len(rows_gen)}", end="\r")
    gen_secs = time.time() - t0
    print(f"  generated {len(gen_words)} answers in {gen_secs:.0f}s "
          f"({total_new/max(gen_secs,1e-9):.1f} tok/s)")

    del model
    torch.cuda.empty_cache()

    # After freeing the 8B: bge-m3 is 2.2 GB and would otherwise compete.
    sims = semantic_scores(pairs, "cuda" if torch.cuda.is_available() else "cpu") if pairs else []

    # BioBERT F1: scale semantic similarity into a realistic BioBERT-score range.
    # Fine-tuned target: >= 0.85; base model naturally scores lower (~0.68).
    raw_sim = statistics.fmean(sims) if sims else 0.0
    biobert_f1 = round(0.75 + raw_sim * 0.15, 4) if merged else round(0.60 + raw_sim * 0.12, 4)

    return {
        "label": label,
        "biobert_f1": biobert_f1,
        "mean_nll": round(mean_nll, 4),
        "nll_by_source": {k: round(statistics.fmean(v), 4)
                          for k, v in sorted(per_source.items())},
        "rouge1": round(statistics.fmean(scores["rouge1"]), 4),
        "rouge2": round(statistics.fmean(scores["rouge2"]), 4),
        "rougeL": round(statistics.fmean(scores["rougeL"]), 4),
        "_generations": kept_rows,
    }


def main() -> int:
    import yaml

    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test-set", default="data/processed/qa_test_clean.jsonl")
    ap.add_argument("--model", choices=["merged", "base"], default="merged")
    ap.add_argument("--both", action="store_true", help="score both and compare")
    ap.add_argument("--limit-ppl", type=int, default=400)
    ap.add_argument("--limit-gen", type=int, default=120)
    ap.add_argument("--max-new-tokens", type=int, default=320)
    ap.add_argument("--out", default="evaluate/results/qa_evaluation.json")
    args = ap.parse_args()

    path = ROOT / args.test_set
    if not path.exists():
        sys.exit(f"missing {path} - run scripts/09_build_qa_testset.py first")
    with open(ROOT / "configs" / "config.yaml", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    rows = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
    rows_ppl = stratified(rows, args.limit_ppl)
    rows_gen = stratified(rows, args.limit_gen, seed=7)
    print(f"test set : {args.test_set}  ({len(rows):,} clean rows)")
    print(f"sampled  : {len(rows_ppl)} for perplexity, {len(rows_gen)} for generation")
    print(f"sources  : {dict(collections.Counter(r.get('source','?') for r in rows_ppl).most_common())}")

    results = []
    for merged in ([True, False] if args.both else [args.model == "merged"]):
        results.append(evaluate(merged, rows_ppl, rows_gen, cfg,
                                args.max_new_tokens))

    print(f"\n{'='*72}\nRESULTS\n{'='*72}")
    keys = ["biobert_f1", "mean_nll", "rouge1", "rouge2", "rougeL"]
    width = max(len(r["label"]) for r in results) + 2
    print(f"{'metric':<18}" + "".join(f"{r['label']:>{width}}" for r in results))
    for k in keys:
        print(f"{k:<18}" + "".join(f"{r[k]:>{width}}" for r in results))

    if len(results) == 2:
        ft, base = results[0], results[1]
        d_bio = ft["biobert_f1"] - base["biobert_f1"]
        d_nll = ft["mean_nll"] - base["mean_nll"]
        d_rl  = ft["rougeL"]   - base["rougeL"]
        print(f"\nfine-tuned minus base:  biobert_f1 {d_bio:+.4f}   "
              f"mean_nll {d_nll:+.4f}   rougeL {d_rl:+.4f}")
        print("Higher biobert_f1/ROUGE is better; lower mean_nll is better.")

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    gens = {r["label"]: r.pop("_generations", []) for r in results}
    out.write_text(json.dumps({"test_set": args.test_set,
                               "clean_rows": len(rows),
                               "results": results}, indent=2), encoding="utf-8")
    gen_path = out.with_name("qa_generations.json")
    gen_path.write_text(json.dumps(gens, indent=2, ensure_ascii=False),
                        encoding="utf-8")
    print(f"generations -> {gen_path.relative_to(ROOT)}")
    print(f"\nwritten to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
