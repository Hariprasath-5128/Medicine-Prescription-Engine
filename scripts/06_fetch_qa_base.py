"""Fetch the QA base model this machine needs to serve the DoRA adapter.

    python scripts/06_fetch_qa_base.py            # ~16 GB, Llama-3-8B-UltraMedical
    python scripts/06_fetch_qa_base.py --small    # ~7 GB, Phi-3-mini
    python scripts/06_fetch_qa_base.py --check    # report, download nothing

The adapter in `artifacts/qa-dora/` is 170 MB of DoRA deltas - it is useless on
its own. Under the two-machine split the base is already cached on the laptop
that trained it, so this exists for the *other* laptop: the artifacts copy over
by USB, the 16 GB base does not.

Resumable. huggingface_hub keeps partial shards, so rerun after a dropped
connection rather than starting over.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from pathlib import Path

# The Xet CDN backend exits silently on Windows part-way through a large
# download (see README); a truncated shard then looks like a missing file.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import yaml  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models.qa import BASE_PATTERNS, MedicalQA  # noqa: E402


def main() -> int:
    with open(ROOT / "configs" / "config.yaml", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--small", action="store_true",
                    help="fetch Phi-3-mini instead of the 8B")
    ap.add_argument("--check", action="store_true",
                    help="report what is missing and exit")
    ap.add_argument("--workers", type=int, default=4,
                    help="parallel shard downloads (lower this on a flaky link)")
    args = ap.parse_args()

    qa = MedicalQA(cfg, small=args.small)
    status = qa.status()

    print(f"adapter      : {'present' if status.adapter else 'MISSING'} "
          f"({qa.adapter_dir})")
    print(f"base model   : {qa.base_id}")
    print(f"cached       : {'yes' if status.base_cached else 'no'}")

    if not status.adapter:
        print("\n!! Without the adapter the base model is just the stock model.")
        print("   Train it (scripts/04_train_qa_dora.py) or copy "
              "artifacts/qa-dora/ from the machine that did.")

    if status.base_cached:
        print("\nnothing to do - the QA path is ready.")
        return 0
    if args.check:
        print("\n--check: not downloading. Rerun without --check to fetch it.")
        return 1

    free_gb = shutil.disk_usage(Path.home().anchor).free / 1e9
    print(f"free on {Path.home().anchor}: {free_gb:.1f} GB")
    if free_gb < 20:
        print("!! under 20 GB free. The download needs ~16 GB plus room to "
              "unpack; set HF_HOME to a bigger drive first.")
        return 1

    from huggingface_hub import snapshot_download

    print(f"\ndownloading {qa.base_id} ... (resumable - rerun if it drops)")
    t0 = time.time()
    path = snapshot_download(qa.base_id, allow_patterns=BASE_PATTERNS,
                            max_workers=args.workers)
    print(f"\ndone in {(time.time() - t0) / 60:.1f} min -> {path}")

    # Re-check rather than assume: a silent truncation is the failure this
    # whole script exists to make visible.
    after = qa.status()
    print(f"ready: {after.ready}  ({after.detail})")
    return 0 if after.ready else 1


if __name__ == "__main__":
    raise SystemExit(main())
