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


def test_train_resumes_from_last(tmp_path, capsys, monkeypatch):
    import ayamra_asr.train as T
    from ayamra_asr.data.prepare import prepare_split

    clips = [{"audio_id": f"c{i}", "transcript": "fever", "country": "GH",
              "audio": {"array": torch.randn(8_000).numpy(), "sampling_rate": 16_000}}
             for i in range(4)]
    for split in ("train", "dev"):
        prepare_split(clips, str(tmp_path / "feats" / split))
    cfg = {"data": {"max_seconds": 20},
           "model": {"n_mels": N_MELS, "hidden": 16, "layers": 1, "dropout": 0.0, "cell": "gru"},
           "train": {"epochs": 2, "batch_size": 2, "lr": 1e-3, "grad_clip": 400, "num_workers": 0}}
    data, out = str(tmp_path / "feats"), str(tmp_path / "ck")

    # Simulate a disconnect during epoch 1: the second dev evaluation crashes.
    real_eval, calls = T.evaluate, []
    def flaky_eval(*a):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("disconnected")
        return real_eval(*a)
    monkeypatch.setattr(T, "evaluate", flaky_eval)
    try:
        T.train(cfg, data, out)
    except RuntimeError:
        pass
    assert torch.load(f"{out}/last.pt")["epoch"] == 0

    result = T.train(cfg, data, out)
    assert "resuming from epoch 1" in capsys.readouterr().out
    assert len(result["history"]) == 2


def test_resume_refuses_a_different_config(tmp_path):
    import copy

    import pytest

    import ayamra_asr.train as T
    from ayamra_asr.data.prepare import prepare_split

    clips = [{"audio_id": f"c{i}", "transcript": "fever", "country": "GH",
              "audio": {"array": torch.randn(8_000).numpy(), "sampling_rate": 16_000}}
             for i in range(4)]
    for split in ("train", "dev"):
        prepare_split(clips, str(tmp_path / "feats" / split))
    cfg = {"data": {"max_seconds": 20},
           "model": {"n_mels": N_MELS, "hidden": 16, "layers": 1, "dropout": 0.0, "cell": "gru"},
           "train": {"epochs": 1, "batch_size": 2, "lr": 1e-3, "grad_clip": 400, "num_workers": 0}}
    data, out = str(tmp_path / "feats"), str(tmp_path / "ck")
    T.train(cfg, data, out)
    saved = (tmp_path / "ck" / "last.pt").read_bytes()

    # Each of these would crash (epochs, hidden) or silently mix two experiments (lr, cell).
    for section, key, value in [("train", "epochs", 2), ("model", "hidden", 32),
                                ("train", "lr", 5e-4), ("model", "cell", "lstm")]:
        changed = copy.deepcopy(cfg)
        changed[section][key] = value
        with pytest.raises(ValueError, match=f"{section}.{key}"):
            T.train(changed, data, out)
    assert (tmp_path / "ck" / "last.pt").read_bytes() == saved  # refusing leaves the run untouched

    # Settings that don't change the experiment are allowed.
    safe = copy.deepcopy(cfg)
    safe["train"]["num_workers"] = 2
    T.train(safe, data, out)


def test_config_changes_lists_added_and_removed_settings():
    from ayamra_asr.train import config_changes

    old = {"model": {"hidden": 16, "dropout": 0.1}, "train": {"num_workers": 0}}
    new = {"model": {"hidden": 16, "spec_augment": True}, "train": {"num_workers": 4}}
    assert config_changes(old, new) == ["model.dropout: 0.1 -> (not set)",
                                        "model.spec_augment: (not set) -> True"]
