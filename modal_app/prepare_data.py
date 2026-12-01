"""Download AfriSpeech-200, resample to 16 kHz, compute log-mels, write to the Volume.

Owner: Data & Features Lead.

    # 1. tiny end-to-end check (a few minutes)
    modal run modal_app/prepare_data.py --name tiny --limit 200

    # 2. Ghana subset to develop on (filters the stream by country)
    modal run --detach modal_app/prepare_data.py --name gh --country GH

    # 3. full dataset (long: run detached, see the TODO on sharding)
    modal run --detach modal_app/prepare_data.py --name full

Output: /vol/features/<name>/{train,dev,test}/ (manifest.jsonl + feats/*.pt).
Training picks a feature set with `--features <name>`.

Why: the raw audio is 60+ GB at 44.1 kHz. Log-mel features in float16 for all
173 training hours come to roughly 10 GB, so every training run reads ~10 GB
instead of re-downloading and re-decoding audio.
"""

import json

from common import VOL_PATH, app, hf_secret, image, volume

DATASET = "intronhealth/afrispeech-200"
SPLITS = {"train": "train", "dev": "validation", "test": "test"}


@app.function(image=image, volumes={VOL_PATH: volume}, secrets=[hf_secret],
              cpu=4, memory=8192, timeout=12 * 60 * 60)
def process_split(name: str, split: str, config: str = "all",
                  country: str = "", limit: int = 0) -> dict:
    import os

    import torch
    from datasets import load_dataset

    from ayamra_asr.data.features import log_mel

    ds = load_dataset(DATASET, config, split=SPLITS[split], streaming=True,
                      trust_remote_code=True)
    out = f"{VOL_PATH}/features/{name}/{split}"
    os.makedirs(f"{out}/feats", exist_ok=True)

    seen = kept = skipped = 0
    seconds = 0.0
    with open(f"{out}/manifest.jsonl", "w") as man:
        for ex in ds:
            seen += 1
            if country and ex.get("country") != country:
                continue
            transcript = (ex.get("transcript") or "").strip()
            audio = ex["audio"]
            if not transcript or audio["array"] is None or len(audio["array"]) == 0:
                skipped += 1
                continue
            wav = torch.tensor(audio["array"], dtype=torch.float32)
            dur = len(wav) / audio["sampling_rate"]
            feats = log_mel(wav, audio["sampling_rate"]).half()
            fname = f"{ex['audio_id']}.pt".replace("/", "_")
            torch.save(feats, f"{out}/feats/{fname}")
            man.write(json.dumps({
                "audio_id": ex["audio_id"], "feat_path": f"feats/{fname}",
                "transcript": transcript, "accent": ex.get("accent"),
                "country": ex.get("country"), "domain": ex.get("domain"),
                "gender": ex.get("gender"), "duration": ex.get("duration") or dur,
            }) + "\n")
            kept += 1
            seconds += dur
            if kept % 1000 == 0:
                print(f"{split}: kept {kept} / seen {seen} ({seconds / 3600:.1f} h)")
                volume.commit()
            if limit and kept >= limit:
                break
    volume.commit()
    return {"split": split, "seen": seen, "kept": kept, "skipped": skipped,
            "hours": round(seconds / 3600, 2)}


@app.local_entrypoint()
def main(name: str, config: str = "all", country: str = "", limit: int = 0):
    # The three splits run in parallel, one container each.
    # TODO(data lead): for the full set, also shard train (e.g. by accent config)
    # so ~10 containers share the work instead of one long train job.
    args = [(name, split, config, country, limit) for split in SPLITS]
    for stats in process_split.starmap(args):
        print(stats)
    print(f"Features written to {VOL_PATH}/features/{name}/")
