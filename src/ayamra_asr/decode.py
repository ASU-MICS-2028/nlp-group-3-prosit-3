"""CTC decoding. Owner: RNN Modeling Lead.

greedy_decode: take the most likely symbol per frame. Fast, no extra files.
BeamDecoder: keep the best `beam_width` partial transcripts and score them with a
KenLM word n-gram language model, so "paroceitimol" loses to "paracetamol".
Needs `pip install flashlight-text` and an ARPA file built with KenLM's lmplz.
"""

from __future__ import annotations

import torch

from .data.text import VOCAB, decode_ids


def greedy_decode(log_probs: torch.Tensor, out_lens: torch.Tensor) -> list[str]:
    """Best path: argmax per frame, collapse repeats, drop blanks."""
    best = log_probs.argmax(-1)
    texts = []
    for seq, n in zip(best, out_lens):
        ids = []
        prev = None  # the symbol in the previous frame
        for i in seq[: int(n)].tolist():
            if i != prev:
                ids.append(i)
            prev = i
        texts.append(" ".join(decode_ids(ids).split()))
    return texts


class BeamDecoder:
    """CTC beam search + KenLM word n-gram (torchaudio's flashlight decoder, lexicon-free).
    alpha = LM weight, beta = bonus per word (stops the LM favouring short outputs).
    Tune both on dev, never on test. Needs `pip install flashlight-text`."""

    def __init__(self, lm_path: str | None, alpha: float = 0.5, beta: float = 1.0,
                 beam_width: int = 64):
        from torchaudio.models.decoder import ctc_decoder
        # flashlight wants named blank and word-separator tokens: "-" for blank, "|" for space.
        self.tokens = ["-", "|"] + VOCAB[2:]
        self.decoder = ctc_decoder(lexicon=None, tokens=self.tokens, lm=lm_path, beam_size=beam_width,
                                   lm_weight=alpha, word_score=beta, blank_token="-", sil_token="|")

    def __call__(self, log_probs: torch.Tensor, out_lens: torch.Tensor) -> list[str]:
        hyps = self.decoder(log_probs.float().cpu().contiguous(), out_lens.int().cpu())
        texts = []
        for h in hyps:  # h = this clip's hypotheses, best first (empty if none were found)
            if h:
                # Turn the best hypothesis's token numbers back into characters.
                chars = []
                for i in h[0].tokens.tolist():
                    chars.append(self.tokens[i])
                text = "".join(chars)
                text = text.replace("|", " ")  # word separator -> space
                text = text.replace("-", "")   # drop CTC blanks
                text = " ".join(text.split())  # collapse repeated spaces, trim the ends
            else:
                text = ""
            texts.append(text)
        return texts
