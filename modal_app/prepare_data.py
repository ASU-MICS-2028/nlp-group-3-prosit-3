"""Download AfriSpeech-200, resample to 16 kHz, compute log-mels, write to the Volume.

Owner: Data & Features Lead.

    modal run modal_app/prepare_data.py --config ghana_subset   # small, do this first
    modal run modal_app/prepare_data.py --config all            # full ~200 h

Why: the raw audio is 60+ GB at 44.1 kHz. Log-mel features in float16 for all
173 training hours come to roughly 10 GB, so every training run reads ~10 GB
instead of re-downloading and re-decoding audio.
"""

import json

from common import VOL_PATH, app, hf_secret, image, volume

DATASET = "intronhealth/afrispeech-200"
SPLITS = {"train": "train", "dev": "validation", "test": "test"}


@app.function(image=image, volumes={VOL_PATH: volume}, secrets=[hf_secret],
              cpu=4, memory=8192, timeout=6 * 60 * 60)
def process_split(config: str, split: str, limit: int | None = None) -> int:
    import torch
    from datasets import load_dataset

    from ayamra_asr.data.features import log_mel

    ds = load_dataset(DATASET, config, split=SPLITS[split], streaming=True,
                      trust_remote_code=True)
    out = f"{VOL_PATH}/features/{split}"
    import os
    os.makedirs(f"{out}/feats", exist_ok=True)

    n = 0
    with open(f"{out}/manifest.jsonl", "w") as man:
        for ex in ds:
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
def main(config: str = "all", limit: int = 0):
    # TODO(data lead): "ghana_subset" is not a real HF config. Either loop over the
    # Ghanaian accent configs (twi, ewe, ga, fante, ...) or filter on country=="GH".
    # TODO(data lead): for the full set, shard each split and use process_split.map()
    # so many containers run in parallel instead of one long job.
    for split in SPLITS:
        n = process_split.remote(config, split, limit or None)
        print(f"{split}: wrote {n} clips")
