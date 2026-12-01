"""CTC decoding. Owner: RNN Modeling Lead.

Greedy decoding is enough to start. TODO: beam search with a KenLM language
model trained on clinical text (torchaudio.models.decoder.ctc_decoder).
"""

from __future__ import annotations

import torch

from .data.text import decode_ids


def greedy_decode(log_probs: torch.Tensor, out_lens: torch.Tensor) -> list[str]:
    """Best path: argmax per frame, collapse repeats, drop blanks."""
    best = log_probs.argmax(-1)
    texts = []
    for seq, n in zip(best, out_lens):
        ids, prev = [], None
        for i in seq[: int(n)].tolist():
            if i != prev:
                ids.append(i)
            prev = i
        texts.append(" ".join(decode_ids(ids).split()))
    return texts
