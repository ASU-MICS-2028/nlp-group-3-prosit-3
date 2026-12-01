"""Audio side of the pipeline: waveform -> log-mel features.

Owner: Data & Features Lead. SHARED CONTRACT: prepare_data.py (training data) and
serve.py (live dictation) must compute features in exactly the same way, so both
call log_mel() from here. Changing it invalidates trained checkpoints.

What a log-mel is: we cut the audio into 25 ms windows every 10 ms (100 frames per
second), measure how much energy each window has in 80 frequency bands spaced like
human hearing (the mel scale), and take the log, because loudness is perceived on a
log scale. Result: a (frames, 80) grid of numbers the RNN reads like a picture.
"""

from __future__ import annotations

import torch
import torchaudio

SAMPLE_RATE = 16_000   # AfriSpeech audio is 44.1 kHz; speech needs only 16 kHz
N_MELS = 80
WIN_LENGTH = 400       # 25 ms at 16 kHz
HOP_LENGTH = 160       # 10 ms at 16 kHz -> 100 frames per second

_mel = torchaudio.transforms.MelSpectrogram(
    sample_rate=SAMPLE_RATE, n_fft=WIN_LENGTH, win_length=WIN_LENGTH,
    hop_length=HOP_LENGTH, n_mels=N_MELS,
)


def log_mel(wav: torch.Tensor, sample_rate: int) -> torch.Tensor:
    """Waveform (samples,) or (channels, samples) at any rate -> features (frames, N_MELS).

    Steps: mix to mono, resample to 16 kHz, mel spectrogram, log, then normalise each
    of the 80 bands to mean 0 / std 1 within the clip (so microphone loudness matters less).
    """
    wav = torch.as_tensor(wav, dtype=torch.float32)
    if wav.dim() == 2:
        wav = wav.mean(dim=0)          # stereo -> mono
    if sample_rate != SAMPLE_RATE:
        wav = torchaudio.functional.resample(wav, sample_rate, SAMPLE_RATE)
    mel = _mel(wav)                    # (N_MELS, frames)
    feats = torch.log(mel + 1e-6).transpose(0, 1)  # (frames, N_MELS)
    feats = (feats - feats.mean(dim=0)) / (feats.std(dim=0) + 1e-5)
    return feats
