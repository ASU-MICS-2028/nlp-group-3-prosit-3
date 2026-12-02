"""Fast CPU tests: run `pytest` before every PR."""

import torch

from ayamra_asr.data.dataset import collate
from ayamra_asr.data.features import N_MELS, log_mel
from ayamra_asr.data.text import VOCAB, decode_ids, encode, normalize
from ayamra_asr.decode import greedy_decode
from ayamra_asr.metrics import term_recall, wer
from ayamra_asr.models.rnn_ctc import RNNCTC, ctc_loss


def test_normalize():
    assert normalize("Patient took 2 Tablets, café-style!") == "patient took two tablets cafe style"
    assert decode_ids(encode("Hello there")) == "hello there"


def test_log_mel_shape_and_resample():
    wav = torch.randn(2, 44_100)  # 1 s stereo at 44.1 kHz
    feats = log_mel(wav, 44_100)
    assert feats.shape[1] == N_MELS
    assert 95 <= feats.shape[0] <= 105  # ~100 frames per second


def test_model_forward_and_loss():
    model = RNNCTC(len(VOCAB), hidden=64, layers=2)
    batch = collate([
        {"feats": torch.randn(200, N_MELS), "targets": torch.tensor(encode("blood pressure")), "meta": {}},
        {"feats": torch.randn(120, N_MELS), "targets": torch.tensor(encode("malaria")), "meta": {}},
    ])
    lp, ol = model(batch["feats"], batch["feat_lens"])
    assert lp.shape[0] == 2 and lp.shape[2] == len(VOCAB)
    assert ol.tolist() == [50, 30]
    loss = ctc_loss(lp, ol, batch["targets"], batch["target_lens"])
    loss.backward()
    assert torch.isfinite(loss)
    assert len(greedy_decode(lp, ol)) == 2


def test_metrics():
    assert wer(["take two tablets"], ["Take 2 tablets"]) == 0.0
    assert term_recall(["start metformin now"], ["start met for min now"], ["metformin"]) == 0.0


def test_prepare_split_roundtrip(tmp_path):
    from ayamra_asr.data.dataset import FeatureDataset
    from ayamra_asr.data.prepare import prepare_split

    def clip(i, country, text):
        return {"audio_id": f"spk/{i}", "transcript": text, "country": country,
                "audio": {"array": torch.randn(16_000).numpy(), "sampling_rate": 16_000}}

    examples = [clip(0, "GH", "blood pressure"), clip(1, "NG", "malaria"),
                clip(2, "Ghana", ""), clip(3, "gh", "fever")]
    stats = prepare_split(examples, str(tmp_path / "train"), subset="ghana", label="train")
    assert (stats["seen"], stats["kept"], stats["skipped"]) == (4, 2, 1)

    ds = FeatureDataset(str(tmp_path), "train")
    assert len(ds) == 2 and ds[0]["feats"].shape[1] == N_MELS

