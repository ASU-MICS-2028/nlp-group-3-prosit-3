"""Score an RNN checkpoint on dev or test. Owner: Baseline & Evaluation Lead.

Writes the same report.json fields as baselines/whisper/zero_shot.ipynb, so the RNN and
Whisper rows of the results table line up.

    python -m ayamra_asr.eval --ckpt best.pt --data data/features/full --split test --out eval/bigru-v1-test
    # with beam search + KenLM; --tune picks alpha/beta on the split first (only ever tune on dev)
    python -m ayamra_asr.eval ... --split dev --lm lm.arpa --tune

Outputs in --out: report.json, predictions.jsonl, worst50.csv (and tune.json with --tune).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import time
from collections import Counter
from multiprocessing import get_context

import jiwer
import torch
from torch.utils.data import DataLoader, Subset

from . import metrics
from .data.dataset import FRAMES_PER_SECOND, FeatureDataset, collate
from .data.text import VOCAB, normalize
from .decode import BeamDecoder, greedy_decode
from .models.rnn_ctc import RNNCTC

META = ["domain", "country", "gender", "accent"]
GRID = [(a, b) for a in (0.5, 1.0, 2.0) for b in (0.0, 1.5)]


def load_model(ckpt: str, device: str) -> RNNCTC:
    ck = torch.load(ckpt, map_location=device)
    model = RNNCTC(len(VOCAB), **ck["cfg"]["model"]).to(device).eval()
    model.load_state_dict(ck["model"])
    return model


@torch.no_grad()
def run_model(model, ds, device: str, batch_size: int = 32):
    """Per-clip log-probs as numpy (frames, vocab), the manifest rows, and model seconds."""
    # Batch clips of similar length together: less padding, faster.
    order = sorted(range(len(ds)), key=lambda i: float(ds.rows[i].get("duration") or 0))
    dl = DataLoader(Subset(ds, order), batch_size=batch_size, collate_fn=collate, num_workers=4)
    outs, rows, secs = [], [], 0.0
    for b in dl:
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        lp, ol = model(b["feats"].to(device), b["feat_lens"].to(device))
        if device == "cuda":
            torch.cuda.synchronize()
        secs += time.perf_counter() - t0
        lp, ol = lp.float().cpu(), ol.cpu()
        outs += [lp[i, : int(ol[i])].numpy() for i in range(len(ol))]
        for m, n in zip(b["meta"], b["feat_lens"]):
            rows.append({**m, "seconds": int(n) / FRAMES_PER_SECOND})
    return outs, rows, secs


_DEC = None


def _init(lm, alpha, beta):
    global _DEC
    _DEC = BeamDecoder(lm, alpha, beta)


def _beam(x):
    return _DEC(torch.from_numpy(x)[None], torch.tensor([len(x)]))[0]


def decode(outs, lm: str | None = None, alpha: float = 0.5, beta: float = 1.0,
           beam: bool = False) -> list[str]:
    if not beam:
        return [greedy_decode(torch.from_numpy(x)[None], torch.tensor([len(x)]))[0] for x in outs]
    # One decoder per worker process; the C++ beam search is single-threaded.
    with get_context("fork").Pool(os.cpu_count(), initializer=_init, initargs=(lm, alpha, beta)) as pool:
        return pool.map(_beam, outs, chunksize=16)


def build_report(rows, hyps, terms, model_secs, **info) -> dict:
    refs = [r["transcript"] for r in rows]
    metas = [{k: (r.get(k) or "unknown") for k in META} for r in rows]
    hours = sum(r["seconds"] for r in rows) / 3600

    def by(key):
        w = metrics.wer_by(refs, hyps, metas, key)
        n = Counter(m[key] for m in metas)
        return {g: {"wer": round(w[g], 4), "n": n[g]} for g in sorted(w, key=lambda g: -n[g])}

    return {
        **info, "n_clips": len(rows), "audio_hours": round(hours, 2),
        "wer": round(metrics.wer(refs, hyps), 4),
        "cer": round(metrics.cer(refs, hyps), 4),
        "term_recall": round(metrics.term_recall(refs, hyps, terms), 4),
        "rtf": round(model_secs / 3600 / hours, 5) if hours else None,  # model time only
        "gpu_hours": round(model_secs / 3600, 4),
        "wer_by": {k: by(k) for k in META},
    }


@torch.no_grad()
def cpu_latency(ckpt: str, ds, n: int = 20) -> dict:
    """Batch-of-1 latency on CPU, the way serve.py runs it (greedy, one clip per request)."""
    model = load_model(ckpt, "cpu")
    lat = []
    for i in range(min(n + 1, len(ds))):
        feats = ds[i]["feats"][None]
        t0 = time.perf_counter()
        lp, ol = model(feats, torch.tensor([feats.shape[1]]))
        greedy_decode(lp, ol)
        if i:  # skip the warm-up call
            lat.append((time.perf_counter() - t0) * 1000)
    return {"median": round(statistics.median(lat)), "max": round(max(lat)), "device": "cpu"} if lat else {}


def write_outputs(out: str, report: dict, rows, hyps) -> None:
    os.makedirs(out, exist_ok=True)
    json.dump(report, open(f"{out}/report.json", "w"), indent=2)
    with open(f"{out}/predictions.jsonl", "w") as f:
        for r, h in zip(rows, hyps):
            f.write(json.dumps({"audio_id": r["audio_id"], "ref": r["transcript"], "hyp": h,
                                "duration": r["seconds"], **{k: r.get(k) for k in META}}) + "\n")
    scored = []
    for r, h in zip(rows, hyps):
        ref = normalize(r["transcript"])
        if ref:
            scored.append({**r, "hyp": h, "wer": jiwer.wer(ref, normalize(h) or "<empty>")})
    scored.sort(key=lambda r: -r["wer"])
    with open(f"{out}/worst50.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["audio_id", "wer", "accent", "country", "domain",
                                          "seconds", "transcript", "hyp"], extrasaction="ignore")
        w.writeheader()
        w.writerows(scored[:50])


def main(a) -> dict:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ds = FeatureDataset(a.data, a.split)  # no max_seconds: score every clip
    outs, rows, secs = run_model(load_model(a.ckpt, device), ds, device)
    refs = [r["transcript"] for r in rows]
    terms = [t.strip() for t in open(a.terms) if t.strip() and not t.startswith("#")]

    alpha, beta, beam = a.alpha, a.beta, bool(a.lm or a.beam)
    if a.tune:
        tried = []
        for al, be in GRID:
            w = metrics.wer(refs, decode(outs, a.lm, al, be, beam=True))
            tried.append({"alpha": al, "beta": be, "wer": round(w, 4)})
            print(f"alpha {al} beta {be}: WER {w:.4f}", flush=True)
        best = min(tried, key=lambda t: t["wer"])
        alpha, beta = best["alpha"], best["beta"]
        os.makedirs(a.out, exist_ok=True)
        json.dump({"split": a.split, "tried": tried, "best": best}, open(f"{a.out}/tune.json", "w"), indent=2)

    hyps = decode(outs, a.lm, alpha, beta, beam)
    decoding = (f"beam 64, KenLM {os.path.basename(a.lm)}, alpha {alpha}, beta {beta}" if a.lm
                else "beam 64, no LM" if beam else "greedy")
    report = build_report(rows, hyps, terms, secs, run=os.path.basename(a.out.rstrip("/")),
                          model=a.ckpt, split=a.split, decoding=decoding,
                          gpu=torch.cuda.get_device_name(0) if device == "cuda" else "cpu")
    report["latency_ms_batch1"] = cpu_latency(a.ckpt, ds)
    write_outputs(a.out, report, rows, hyps)
    print(f"{report['run']} on {a.split} ({decoding}): {len(rows)} clips, {report['audio_hours']} h | "
          f"WER {report['wer']:.3f} | CER {report['cer']:.3f} | term recall {report['term_recall']:.3f} | "
          f"CPU latency {report['latency_ms_batch1'].get('median')} ms", flush=True)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--data", default="data/features/full")
    p.add_argument("--split", default="test", choices=["dev", "test"])
    p.add_argument("--out", required=True)
    p.add_argument("--terms", default="configs/medical_terms.txt")
    p.add_argument("--lm", help="KenLM .arpa or .bin file; enables beam search")
    p.add_argument("--beam", action="store_true", help="beam search without an LM")
    p.add_argument("--alpha", type=float, default=0.5)
    p.add_argument("--beta", type=float, default=1.0)
    p.add_argument("--tune", action="store_true", help="grid-search alpha/beta on this split first")
    main(p.parse_args())
