"""Read the features written by ayamra_asr.data.prepare and batch them for training.

Owner: Data & Features Lead.

Expected layout (one folder per split):
    <root>/<split>/manifest.jsonl     one JSON line per clip: audio_id, feat_path,
                                      transcript, accent, country, domain, gender, duration
    <root>/<split>/feats/<id>.pt      float16 tensor (frames, N_MELS)
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from .features import HOP_LENGTH, SAMPLE_RATE
from .text import encode

FRAMES_PER_SECOND = SAMPLE_RATE // HOP_LENGTH  # 100


class FeatureDataset(Dataset):
    """One item = {"feats": (frames, 80), "targets": character ids, "meta": manifest row}."""

    def __init__(self, root: str, split: str, max_seconds: float | None = None):
        self.dir = Path(root) / split
        # One JSON object per line; blank lines are skipped.
        rows = []
        for line in open(self.dir / "manifest.jsonl"):
            if line.strip():
                rows.append(json.loads(line))
        kept = []
        for row in rows:
            if not encode(row.get("transcript") or ""):
                continue  # nothing to learn from an empty transcript
            dur = row.get("duration")
            if max_seconds and dur and float(dur) > max_seconds:
                continue  # very long clips blow up GPU memory
            kept.append(row)
        self.rows = kept
        print(f"{split}: kept {len(kept)} of {len(rows)} clips")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> dict:
        row = self.rows[i]
        feats = torch.load(self.dir / row["feat_path"]).float()
        targets = torch.tensor(encode(row["transcript"]), dtype=torch.long)
        return {"feats": feats, "targets": targets, "meta": row}


def collate(batch: list[dict]) -> dict:
    """Pad clips of different lengths into one batch, and keep the true lengths for CTC."""
    feats = [b["feats"] for b in batch]
    targets = [b["targets"] for b in batch]
    return {
        "feats": pad_sequence(feats, batch_first=True),              # (B, T_max, 80)
        "feat_lens": torch.tensor([f.shape[0] for f in feats]),      # (B,)
        "targets": pad_sequence(targets, batch_first=True),          # (B, S_max)
        "target_lens": torch.tensor([t.shape[0] for t in targets]),  # (B,)
        "meta": [b["meta"] for b in batch],
    }
