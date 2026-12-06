"""Training loop for the RNN-CTC model. Owner: RNN Modeling Lead.

    python -m ayamra_asr.train --data data/features/full --out <dir>

On Colab, point --out at Google Drive: rerunning the same command after a
disconnect resumes from <dir>/last.pt (see docs/colab.md).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

from .data.dataset import FeatureDataset, collate
from .data.text import VOCAB
from .decode import greedy_decode
from .metrics import wer
from .models.rnn_ctc import RNNCTC, ctc_loss

# Settings that may change between a run and its resume without changing the experiment.
RESUME_SAFE_KEYS = {"train.num_workers"}


def _flatten(cfg: dict, prefix: str = "") -> dict:
    """{"train": {"lr": 1e-3}} -> {"train.lr": 1e-3}"""
    flat = {}
    for key, value in cfg.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            flat.update(_flatten(value, name + "."))
        else:
            flat[name] = value
    return flat


def config_changes(saved: dict, current: dict) -> list[str]:
    """Settings that differ between a checkpoint's config and the current one."""
    old = _flatten(saved)
    new = _flatten(current)
    changes = []
    for key in sorted(old.keys() | new.keys()):
        if key in RESUME_SAFE_KEYS:
            continue
        if key not in old or key not in new or old[key] != new[key]:
            if key in old:
                before = repr(old[key])
            else:
                before = "(not set)"
            if key in new:
                after = repr(new[key])
            else:
                after = "(not set)"
            changes.append(f"{key}: {before} -> {after}")
    return changes


def spec_augment(feats: torch.Tensor, freq_masks: int = 2, freq_width: int = 27,
                 time_masks: int = 2, time_width: int = 50) -> torch.Tensor:
    """SpecAugment (Park et al., 2019): zero random frequency bands and time spans of each
    training clip, so the model can't memorise exact spectrograms. feats: (B, T, F),
    already normalised to mean 0, so zero is a neutral value."""
    b, t, f = feats.shape
    feats = feats.clone()
    for i in range(b):
        for _ in range(freq_masks):
            w = int(torch.randint(0, freq_width + 1, ()))
            s = int(torch.randint(0, max(1, f - w), ()))
            feats[i, :, s:s + w] = 0
        for _ in range(time_masks):
            w = int(torch.randint(0, time_width + 1, ()))
            s = int(torch.randint(0, max(1, t - w), ()))
            feats[i, s:s + w, :] = 0
    return feats


def train(cfg: dict, data_root: str, out_dir: str, init: str | None = None) -> dict:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    train_ds = FeatureDataset(data_root, "train", cfg["data"]["max_seconds"])
    dev_ds = FeatureDataset(data_root, "dev", cfg["data"]["max_seconds"])
    dl = DataLoader(train_ds, batch_size=cfg["train"]["batch_size"], shuffle=True,
                    collate_fn=collate, num_workers=cfg["train"]["num_workers"])
    dev_dl = DataLoader(dev_ds, batch_size=cfg["train"]["batch_size"], collate_fn=collate)

    # The ** passes each model setting as a named argument: RNNCTC(29, hidden=512, layers=4, ...).
    model = RNNCTC(len(VOCAB), **cfg["model"])
    model = model.to(device)
    if init:  # start from another run's weights (fresh optimizer and schedule)
        model.load_state_dict(torch.load(init, map_location=device)["model"])
        print(f"initialised from {init}")
    augment = cfg["train"].get("spec_augment")
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["train"]["lr"])
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=cfg["train"]["lr"], total_steps=cfg["train"]["epochs"] * len(dl))

    best = float("inf")
    history = []
    start = 0
    # Resume after a disconnect (Colab): last.pt holds everything needed to continue.
    if (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location=device)
        if "opt" in ck:
            # Resuming with different settings would crash (model shape, OneCycleLR total steps)
            # or silently keep the old optimizer and schedule. Refuse instead.
            changes = config_changes(ck["cfg"], cfg)
            if changes:
                raise ValueError(
                    f"{out} holds a run with a different config, so it can't be resumed:\n  "
                    + "\n  ".join(changes)
                    + "\nUse a new --out folder for a new experiment, or the original config to resume.")
            model.load_state_dict(ck["model"])
            opt.load_state_dict(ck["opt"])
            sched.load_state_dict(ck["sched"])
            start = ck["epoch"] + 1  # continue with the epoch after the last finished one
            best = ck["best"]
            history = ck["history"]
            print(f"resuming from epoch {start} (best dev WER {best:.3f})")

    for epoch in range(start, cfg["train"]["epochs"]):
        model.train()
        for step, b in enumerate(dl):
            feats = b["feats"].to(device)
            if augment:
                # The ** passes the config's settings as named arguments, e.g. freq_masks=2.
                feats = spec_augment(feats, **augment)
            lp, ol = model(feats, b["feat_lens"].to(device))
            loss = ctc_loss(lp, ol, b["targets"].to(device), b["target_lens"].to(device))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["train"]["grad_clip"])
            opt.step()
            sched.step()
            if step % 50 == 0:
                print(f"epoch {epoch} step {step} loss {loss.item():.3f}", flush=True)

        dev_wer = evaluate(model, dev_dl, device)
        history.append({"epoch": epoch, "dev_wer": dev_wer})
        print(f"epoch {epoch} dev WER {dev_wer:.3f}", flush=True)
        if dev_wer < best:
            best = dev_wer
            torch.save({"model": model.state_dict(), "cfg": cfg}, out / "best.pt")
        # Write then rename, so a disconnect mid-save never leaves a broken last.pt.
        torch.save({"model": model.state_dict(), "cfg": cfg, "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "epoch": epoch, "best": best,
                    "history": history}, out / "last.pt.tmp")
        (out / "last.pt.tmp").replace(out / "last.pt")
        (out / "history.json").write_text(json.dumps(history, indent=2))

    return {"best_dev_wer": best, "history": history}


@torch.no_grad()
def evaluate(model, dl, device) -> float:
    model.eval()
    refs = []
    hyps = []
    for b in dl:
        lp, ol = model(b["feats"].to(device), b["feat_lens"].to(device))
        hyps += greedy_decode(lp.cpu(), ol.cpu())
        refs += [m["transcript"] for m in b["meta"]]
    return wer(refs, hyps)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/rnn_base.yaml")
    p.add_argument("--data", default="data/features")
    p.add_argument("--out", default="checkpoints/local")
    p.add_argument("--init", help="best.pt of an earlier run to start from")
    a = p.parse_args()
    train(yaml.safe_load(open(a.config)), a.data, a.out, a.init)
