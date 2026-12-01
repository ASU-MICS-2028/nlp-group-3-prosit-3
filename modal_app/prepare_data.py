"""Download AfriSpeech-200, resample to 16 kHz, compute log-mels, write to the Volume.

Owner: Data & Features Lead.

    modal run modal_app/prepare_data.py --subset ghana   # small, do this first
    modal run modal_app/prepare_data.py --subset all     # full ~200 h

Dataset: evie-8/afrispeech-200, the lecturer-approved open Parquet copy of
AfriSpeech-200 (the official intronhealth/afrispeech-200 is gated). Cite the
original paper: Olatunji et al. (2023), TACL.

Why: the raw audio is 60+ GB at 44.1 kHz. Log-mel features in float16 for all
173 training hours come to roughly 10 GB, so every training run reads ~10 GB
instead of re-downloading and re-decoding audio.
"""

import json

from common import VOL_PATH, app, hf_secret, image, volume

DATASET = "evie-8/afrispeech-200"
# Our split name -> the split name in the Parquet copy.
SPLITS = {"train": "train", "dev": "dev", "test": "test"}
SUBSETS = ("all", "ghana")


def keep(ex: dict, subset: str) -> bool:
    """Should this clip go into the chosen subset?"""
    if subset == "all":
        return True
    # The copy has a single "default" config, so we filter on the country column.
    country = (ex.get("country") or "").strip().lower()
    return country in {"gh", "ghana"}


@app.function(image=image, volumes={VOL_PATH: volume}, secrets=[hf_secret],
              cpu=4, memory=8192, timeout=6 * 60 * 60)
def process_split(subset: str, split: str, limit: int | None = None) -> int:
    import torch
    from datasets import load_dataset

    from ayamra_asr.data.features import log_mel

    # Parquet copy: no loading script, so no config name and no trust_remote_code.
    ds = load_dataset(DATASET, split=SPLITS[split], streaming=True)
    out = f"{VOL_PATH}/features/{split}"
    import os
    os.makedirs(f"{out}/feats", exist_ok=True)

    n = 0
    with open(f"{out}/manifest.jsonl", "w") as man:
        for ex in ds:
            if not keep(ex, subset):
                continue
            audio = ex["audio"]
            wav = torch.tensor(audio["array"], dtype=torch.float32)
            feats = log_mel(wav, audio["sampling_rate"]).half()
            name = f"{ex['audio_id']}.pt".replace("/", "_")
            torch.save(feats, f"{out}/feats/{name}")
            man.write(json.dumps({
                "audio_id": ex["audio_id"], "feat_path": f"feats/{name}",
                "transcript": ex["transcript"], "accent": ex.get("accent"),
                "country": ex.get("country"), "domain": ex.get("domain"),
                "gender": ex.get("gender"), "duration": ex.get("duration"),
            }) + "\n")
            n += 1
            if n % 1000 == 0:
                print(f"{split}: {n} clips")
                volume.commit()
            if limit and n >= limit:
                break
    volume.commit()
    return n


@app.local_entrypoint()
def main(subset: str = "all", limit: int = 0):
    if subset not in SUBSETS:
        raise ValueError(f"--subset must be one of {SUBSETS}, got {subset!r}")
    # TODO(data lead): for the full set, shard each split and use process_split.map()
    # so many containers run in parallel instead of one long job.
    for split in SPLITS:
        n = process_split.remote(subset, split, limit or None)
        print(f"{split}: wrote {n} clips")
