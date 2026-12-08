"""Transcribe a split with a Whisper model, with the same settings as the zero-shot baseline
(baselines/whisper/zero_shot.ipynb): greedy decoding, language forced to English, 30 s chunks, fp16.

    python baselines/whisper_ft/transcribe.py --model /content/runs/whisper-small-full/final \
        --out /content/eval/whisper-small-full-test

Writes <out>/predictions.jsonl in the same format as the baseline, so
baselines/whisper/analyse_errors.py can score it unchanged.
"""
import argparse
import json
import os
import statistics
import time

import torch
from datasets import Audio, load_dataset
from transformers import pipeline

META = ["accent", "country", "domain", "gender", "age_group", "speaker_id"]
GEN = {"language": "english", "task": "transcribe"}


def main(a):
    os.makedirs(a.out, exist_ok=True)
    asr = pipeline("automatic-speech-recognition", model=a.model, dtype=torch.float16,
                   device=0, chunk_length_s=30)
    ds = load_dataset("evie-8/afrispeech-200", split=a.split, streaming=True)
    ds = ds.cast_column("audio", Audio(sampling_rate=16_000))

    def flush(batch, out):
        inputs = []
        for ex in batch:
            inputs.append({"raw": ex["audio"]["array"], "sampling_rate": 16_000})
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        results = asr(inputs, batch_size=a.batch, generate_kwargs=GEN)
        torch.cuda.synchronize()
        secs = time.perf_counter() - t0
        audio_secs = 0.0
        for ex in batch:
            audio_secs += len(ex["audio"]["array"]) / 16_000
        for ex, r in zip(batch, results):
            dur = len(ex["audio"]["array"]) / 16_000
            row = {"audio_id": ex["audio_id"], "ref": ex["transcript"], "hyp": r["text"].strip(),
                   "duration": dur, "gpu_secs": secs * dur / audio_secs}
            for k in META:
                row[k] = ex.get(k)
            out.write(json.dumps(row) + "\n")
        out.flush()

    batch = []
    n = 0
    with open(f"{a.out}/predictions.jsonl", "w") as out:
        for ex in ds:
            if a.limit and n + len(batch) >= a.limit:
                break
            if not (ex.get("transcript") or "").strip():
                continue
            batch.append(ex)
            if len(batch) == 256:
                flush(batch, out)
                n += len(batch)
                print("done", n, flush=True)
                batch = []
        if batch:
            flush(batch, out)
            n += len(batch)
    print("finished", n, flush=True)

    # Latency per request, batch size 1, as in the baseline (first call is a warm-up).
    lat = []
    sample = ds.take(21)
    for i, ex in enumerate(sample):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        asr({"raw": ex["audio"]["array"], "sampling_rate": 16_000}, generate_kwargs=GEN)
        torch.cuda.synchronize()
        if i > 0:
            lat.append((time.perf_counter() - t0) * 1000)
    info = {"latency_ms_batch1": {"median": round(statistics.median(lat)), "max": round(max(lat)),
                                  "gpu": torch.cuda.get_device_name(0)}}
    json.dump(info, open(f"{a.out}/latency.json", "w"), indent=2)
    print(info, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--split", default="test")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--limit", type=int, default=0)  # 0 = whole split; a small number for a smoke test
    main(p.parse_args())
