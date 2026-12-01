"""Smoke test: run this first to check Modal, the Volume, the HF secret and dataset access.

    modal run modal_app/smoke.py

Takes about a minute and costs a few cents. Expected output ends with
"ALL CHECKS PASSED". If a check fails, the message says which step in
docs/modal_setup.md to revisit.
"""

from common import VOL_PATH, app, hf_secret, image, volume

DATASET = "intronhealth/afrispeech-200"
CONFIG = "isizulu"  # a small accent config, so the check downloads little


@app.function(image=image, volumes={VOL_PATH: volume}, secrets=[hf_secret], timeout=20 * 60)
def check() -> dict:
    import os
    import time

    import torch
    from datasets import load_dataset

    from ayamra_asr.data.features import log_mel
    from ayamra_asr.data.text import normalize

    report = {}

    # 1. Volume is mounted and writable
    marker = f"{VOL_PATH}/_smoke/hello.txt"
    os.makedirs(os.path.dirname(marker), exist_ok=True)
    with open(marker, "w") as f:
        f.write(time.ctime())
    volume.commit()
    report["volume"] = "ok"

    # 2. HF token present (secret attached)
    assert os.environ.get("HF_TOKEN"), "HF_TOKEN missing: see 'Hugging Face secret' in docs/modal_setup.md"
    report["hf_secret"] = "ok"

    # 3. Gated dataset readable, and our feature pipeline works on real audio
    ds = load_dataset(DATASET, CONFIG, split="train", streaming=True, trust_remote_code=True)
    samples = []
    for ex in ds.take(3):
        a = ex["audio"]
        feats = log_mel(torch.tensor(a["array"], dtype=torch.float32), a["sampling_rate"])
        samples.append({
            "accent": ex["accent"], "domain": ex["domain"], "country": ex["country"],
            "sr": a["sampling_rate"], "seconds": round(len(a["array"]) / a["sampling_rate"], 1),
            "feat_frames": feats.shape[0], "text": normalize(ex["transcript"])[:60],
        })
    report["dataset"] = samples
    return report


@app.local_entrypoint()
def main():
    r = check.remote()
    print(f"volume:    {r['volume']}")
    print(f"hf secret: {r['hf_secret']}")
    for s in r["dataset"]:
        print(f"sample:    {s}")
    print("ALL CHECKS PASSED")
