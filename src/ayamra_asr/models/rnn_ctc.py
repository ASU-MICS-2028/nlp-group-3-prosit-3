"""DeepSpeech2-style acoustic model: conv front end + bidirectional GRU + CTC head.

Owner: RNN Modeling Lead.

    log-mel (B, T, 80)
      -> 2x Conv2d, stride 2 in time  -> (B, T/4, C*F')
      -> N-layer BiGRU                 -> (B, T/4, 2H)
      -> Linear                        -> (B, T/4, vocab)  log-probs for CTC
"""

from __future__ import annotations

import torch
from torch import nn


class ConvFrontEnd(nn.Module):
    def __init__(self, n_mels: int = 80, channels: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, channels, kernel_size=(11, 41), stride=(2, 2), padding=(5, 20)),
            nn.BatchNorm2d(channels),
            nn.Hardtanh(0, 20, inplace=True),
            nn.Conv2d(channels, channels, kernel_size=(11, 21), stride=(2, 1), padding=(5, 10)),
            nn.BatchNorm2d(channels),
            nn.Hardtanh(0, 20, inplace=True),
        )
        self.out_dim = channels * ((n_mels + 1) // 2)

    def forward(self, x: torch.Tensor, lens: torch.Tensor):
        x = self.net(x.unsqueeze(1))                # (B, C, T', F')
        b, c, t, f = x.shape
        x = x.permute(0, 2, 1, 3).reshape(b, t, c * f)
        lens = ((lens + 1) // 2 + 1) // 2           # two stride-2 convs in time
        return x, lens.clamp(max=t)


class RNNCTC(nn.Module):
    def __init__(self, vocab_size: int, n_mels: int = 80, hidden: int = 512,
                 layers: int = 4, dropout: float = 0.1, cell: str = "gru"):
        super().__init__()
        self.front = ConvFrontEnd(n_mels)
        rnn_cls = {"gru": nn.GRU, "lstm": nn.LSTM}[cell]
        self.rnn = rnn_cls(self.front.out_dim, hidden, num_layers=layers,
                           batch_first=True, bidirectional=True, dropout=dropout)
        self.head = nn.Sequential(nn.LayerNorm(2 * hidden), nn.Linear(2 * hidden, vocab_size))

    def forward(self, feats: torch.Tensor, feat_lens: torch.Tensor):
        """Returns (log_probs (B, T', V), out_lens (B,))."""
        x, lens = self.front(feats, feat_lens)
        packed = nn.utils.rnn.pack_padded_sequence(x, lens.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.rnn(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=x.shape[1])
        return self.head(out).log_softmax(-1), lens


def ctc_loss(log_probs, out_lens, targets, target_lens):
    """nn.CTCLoss wants (T, B, V)."""
    return nn.functional.ctc_loss(log_probs.transpose(0, 1), targets, out_lens, target_lens,
                                  blank=0, zero_infinity=True)
