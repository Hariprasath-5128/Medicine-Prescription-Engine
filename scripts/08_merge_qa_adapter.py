"""Bake the DoRA adapter into the base weights so serving is not 6x slower.

    python scripts/08_merge_qa_adapter.py            # ~16 GB out, ~10 min
    python scripts/08_merge_qa_adapter.py --check    # report, write nothing

## Why this exists

DoRA decomposes each update into a direction and a magnitude, and the magnitude
term needs the norm of the *combined* weight. PEFT cannot fold that into a
4-bit base, so an unmerged QDoRA adapter recomputes it on every forward pass,
for 7 projections across 32 layers, for every generated token.

RTX 5070 Ti, 749-token prompt, greedy, measured after a warmup pass:

    4-bit base + unmerged DoRA    TTFT 1.29 s    1.19 tok/s
    merged, then quantised        TTFT 0.33 s   24.0  tok/s   <- ~20x

At 1.19 tok/s a 400-token answer takes five and a half minutes, which is not a
usable chat. Merged, the same answer takes about seventeen seconds.

## What it does

Loads the base in bf16 on CPU (quantised weights cannot absorb a merge),
folds the adapter in with `merge_and_unload()`, and saves the result. Serving
then quantises the *merged* weights at load time and runs at base speed,
because there is no adapter left to evaluate.

## The tradeoff, stated plainly

Training was QDoRA: the base was quantised **first**, and the adapter learned
on top of those quantised weights. Merging in bf16 and re-quantising applies
the quantisation error in the other order, so the served model is not
numerically identical to the trained one. In practice the difference is small,
and it is a fraction of the error already present in a 4-bit model. Keep the
adapter directory - `--no-merge` on the server falls back to it if you ever
want to compare.

Needs ~20 GB of free RAM and ~16 GB of disk. Close the API server first.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import yaml  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models.qa import MedicalQA, resolve_base_dir  # noqa: E402


def main() -> int:
    with open(ROOT / "configs" / "config.yaml", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    qc = cfg["qa_model"]

    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="report and exit")
    ap.add_argument("--force", action="store_true",
                    help="re-merge even if the output already exists")
    ap.add_argument("--out", default=qc.get("merged_dir", "artifacts/qa-merged"))
    args = ap.parse_args()

    out_dir = ROOT / args.out
    adapter_dir = ROOT / qc["train"]["output_dir"]
    status = MedicalQA(cfg).status()

    print(f"adapter : {adapter_dir}  ({'ok' if status.adapter else 'MISSING'})")
    print(f"base    : {qc['base_model']}  ({'cached' if status.base_cached else 'MISSING'})")
    print(f"output  : {out_dir}")

    if out_dir.exists() and not args.force:
        print("\nalready merged - the server will use it. --force to rebuild.")
        return 0
    if not status.ready:
        print(f"\ncannot merge: {status.detail}")
        return 1
    if args.check:
        print("\n--check: nothing written.")
        return 1

    import psutil
    import torch

    free_ram = psutil.virtual_memory().available / 1e9
    free_disk = shutil.disk_usage(out_dir.anchor).free / 1e9
    print(f"\nfree RAM {free_ram:.1f} GB | free disk on {out_dir.anchor} "
          f"{free_disk:.1f} GB")
    if free_ram < 18:
        print("!! under 18 GB of free RAM. The bf16 base alone is 16 GB - stop "
              "the API server and any training job, then rerun.")
        return 1
    if free_disk < 18:
        print(f"!! under 18 GB free on {out_dir.anchor}. Pass --out on a "
              f"bigger drive.")
        return 1

    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base_dir = resolve_base_dir(qc["base_model"])
    print("\nloading base in bf16 on CPU (quantised weights cannot be merged) ...")
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        base_dir, dtype=torch.bfloat16, device_map="cpu", low_cpu_mem_usage=True,
    )
    print(f"  {time.time() - t0:.0f}s")

    print("attaching adapter and merging ...")
    t0 = time.time()
    model = PeftModel.from_pretrained(model, adapter_dir, torch_device="cpu")
    model = model.merge_and_unload()
    print(f"  {time.time() - t0:.0f}s")

    print(f"saving to {out_dir} ...")
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir, safe_serialization=True)
    # The tokenizer travels with the merged model so serving needs one path,
    # and it must be the adapter's copy - that is the chat template the
    # fine-tune actually trained against.
    AutoTokenizer.from_pretrained(adapter_dir).save_pretrained(out_dir)
    print(f"  {time.time() - t0:.0f}s")

    total = sum(f.stat().st_size for f in out_dir.rglob("*") if f.is_file())
    print(f"\nmerged model: {total / 1e9:.1f} GB in {out_dir}")
    print("The server picks this up automatically - restart uvicorn.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
