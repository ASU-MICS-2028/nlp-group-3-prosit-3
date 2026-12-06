"""AfriSpeech-200 -> log-mel features + manifest. Owner: Data & Features Lead.

Runs anywhere (Colab, laptop); see docs/colab.md:

    python -m ayamra_asr.data.prepare --subset ghana --limit 200 --name tiny
    python -m ayamra_asr.train --data data/features/tiny --out checkpoints/smoke

Output: <root>/<name>/{train,dev,test}/ (manifest.jsonl + feats/*.pt), read by dataset.py.
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Callable, Iterable

import torch

from .features import log_mel

DATASET = "evie-8/afrispeech-200"  # lecturer-approved open Parquet copy; cite Olatunji et al. (2023)
# Our split name -> the split name in the Parquet copy.
SPLITS = {"train": "train", "dev": "dev", "test": "test"}
SUBSETS = ("all", "ghana")


def keep(ex: dict, subset: str) -> bool:
    """Should this clip go into the chosen subset?"""
    if subset == "all":
        return True
    # The copy has a single "default" config, so we filter on the country column.
    return (ex.get("country") or "").strip().lower() in {"gh", "ghana"}


def load_split(split: str, num_shards: int = 1, index: int = 0):
    from datasets import load_dataset
    # Parquet copy: no loading script, so no config name and no trust_remote_code.
    ds = load_dataset(DATASET, split=SPLITS[split], streaming=True)
    # Sharding splits the split's Parquet files between workers.
    return ds.shard(num_shards=num_shards, index=index) if num_shards > 1 else ds


def _do_nothing() -> None:
    """Default checkpoint: nothing to sync."""


def prepare_split(examples: Iterable[dict], out: str, subset: str = "all", limit: int = 0,
                  checkpoint: Callable[[], None] = _do_nothing, label: str = "",
                  manifest: str = "manifest.jsonl") -> dict:
    """Write feats/*.pt + manifest.jsonl for one split into `out`.

    `checkpoint` runs every 1000 clips and at the end (e.g. to sync storage).
    """
    os.makedirs(f"{out}/feats", exist_ok=True)
    seen = kept = skipped = 0
    seconds = 0.0
    with open(f"{out}/{manifest}", "w") as man:
        for ex in examples:
            seen += 1
            if not keep(ex, subset):
                continue
            transcript = (ex.get("transcript") or "").strip()
            audio = ex["audio"]
            if not transcript or audio["array"] is None or len(audio["array"]) == 0:
                skipped += 1
                continue
            wav = torch.tensor(audio["array"], dtype=torch.float32)
            dur = len(wav) / audio["sampling_rate"]
            fname = f"{ex['audio_id']}.pt".replace("/", "_")
            torch.save(log_mel(wav, audio["sampling_rate"]).half(), f"{out}/feats/{fname}")
            man.write(json.dumps({
                "audio_id": ex["audio_id"], "feat_path": f"feats/{fname}",
                "transcript": transcript, "accent": ex.get("accent"),
                "country": ex.get("country"), "domain": ex.get("domain"),
                "gender": ex.get("gender"), "duration": ex.get("duration") or dur,
            }) + "\n")
            kept += 1
            seconds += dur
            if kept % 1000 == 0:
                print(f"{label}: kept {kept} / seen {seen} ({seconds / 3600:.1f} h)")
                checkpoint()
            if limit and kept >= limit:
                break
    checkpoint()
    return {"split": label, "seen": seen, "kept": kept, "skipped": skipped,
            "hours": round(seconds / 3600, 2)}


def _job(args) -> dict:
    split, index, n, out, subset, limit = args
    torch.set_num_threads(1)  # one core per worker; the pool provides the parallelism
    return prepare_split(load_split(split, n, index), out, subset, limit,
                         label=f"{split}[{index}/{n}]", manifest=f"manifest.{index}.jsonl")


if __name__ == "__main__":
    import math
    from multiprocessing import Pool

    p = argparse.ArgumentParser()
    p.add_argument("--subset", choices=SUBSETS, default="all")
    p.add_argument("--limit", type=int, default=0, help="clips per split (0 = all)")
    p.add_argument("--name", default="", help="feature set name (default: the subset)")
    p.add_argument("--root", default="data/features")
    p.add_argument("--workers", type=int, default=1, help="parallel processes")
    a = p.parse_args()
    name = a.name or a.subset

    jobs = []
    for split in SPLITS:
        n = max(1, min(a.workers, load_split(split).n_shards))
        per_shard = math.ceil(a.limit / n) if a.limit else 0
        jobs += [(split, i, n, f"{a.root}/{name}/{split}", a.subset, per_shard) for i in range(n)]
    with Pool(a.workers) as pool:
        for stats in pool.imap_unordered(_job, jobs):
            print(stats, flush=True)

    for split in SPLITS:  # merge the per-shard manifests
        d = f"{a.root}/{name}/{split}"
        # The per-shard files are manifest.0.jsonl, manifest.1.jsonl, ...; skip the merged one.
        parts = []
        for f in os.listdir(d):
            if f.startswith("manifest.") and f != "manifest.jsonl":
                parts.append(f)
        parts = sorted(parts)
        with open(f"{d}/manifest.jsonl", "w") as out:
            for f in parts:
                out.write(open(f"{d}/{f}").read())
                os.remove(f"{d}/{f}")
    print(f"Features written to {a.root}/{name}/", flush=True)
    # Stopping a streamed dataset early (--limit) leaves its download threads
    # waiting forever, so a normal exit hangs at shutdown (seen on Colab).
    # Everything is written and closed by now, so skip interpreter teardown.
    os._exit(0)
