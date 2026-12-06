"""CTC decoding. Owner: RNN Modeling Lead.

greedy_decode: take the most likely symbol per frame. Fast, no extra files.
BeamDecoder: keep the best `beam_width` partial transcripts and score them with a
KenLM word n-gram language model, so "paroceitimol" loses to "paracetamol".
Needs `pip install pyctcdecode kenlm` and an ARPA file (see docs/colab.md).
"""

from __future__ import annotations

import torch

from .data.text import VOCAB, decode_ids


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


class BeamDecoder:
    """CTC beam search + KenLM. alpha = LM weight, beta = bonus per word (stops the LM
    favouring short outputs). Tune both on dev, never on test."""

    def __init__(self, lm_path: str | None, alpha: float = 0.5, beta: float = 1.0,
                 beam_width: int = 64):
        from pyctcdecode import build_ctcdecoder
        labels = [""] + VOCAB[1:]  # pyctcdecode wants "" for the CTC blank
        self.decoder = build_ctcdecoder(labels, kenlm_model_path=lm_path, alpha=alpha, beta=beta)
        self.beam_width = beam_width

    def __call__(self, log_probs: torch.Tensor, out_lens: torch.Tensor) -> list[str]:
        return [" ".join(self.decoder.decode(lp[: int(n)].numpy(), beam_width=self.beam_width).split())
                for lp, n in zip(log_probs, out_lens)]
