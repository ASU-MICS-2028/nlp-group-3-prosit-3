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


def test_normalize_units():
    assert normalize("15mg") == "fifteen milligrams"
    assert normalize("15 mg") == "fifteen milligrams"
    assert normalize("1mg") == "one milligram"                 # singular after one
    assert normalize("2.5ml") == "two point five millilitres"
    assert normalize("70kg") == "seventy kilograms"
    assert normalize("500mcg") == "five hundred micrograms"
    assert normalize("10g") == "ten grams"
    assert normalize("give 15mg daily") == "give fifteen milligrams daily"
    assert normalize("vitamin g and mg") == "vitamin g and mg"  # no number: unchanged
    assert normalize("15 grams") == "fifteen grams"            # already a word: unchanged


def test_normalize_dotted_abbreviations():
    assert normalize("B.P.") == normalize("BP") == "bp"
    assert normalize("at 2 p.m.") == "at two pm"
    assert normalize("given i.v. today") == "given iv today"
    assert normalize("M.A.E. but weak") == "mae but weak"
    assert normalize("take b.i.d") == "take bid"                # no final dot
    assert normalize("Pain in leg. Then rest.") == "pain in leg then rest"  # normal full stops
    assert normalize("2.5ml") == "two point five millilitres"   # decimals untouched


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
    data = str(tmp_path / "feats")
    out = str(tmp_path / "ck")

    # Simulate a disconnect during epoch 1: the second dev evaluation crashes.
    real_eval = T.evaluate
    calls = []
    def flaky_eval(model, dl, device):
        """Stand-in for train.evaluate that crashes on its second call."""
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("disconnected")
        return real_eval(model, dl, device)
    monkeypatch.setattr(T, "evaluate", flaky_eval)
    try:
        T.train(cfg, data, out)
    except RuntimeError:
        pass
    assert torch.load(f"{out}/last.pt")["epoch"] == 0

    result = T.train(cfg, data, out)
    assert "resuming from epoch 1" in capsys.readouterr().out
    assert len(result["history"]) == 2


def test_serve_transcribe(tmp_path, monkeypatch):
    import io
    import shutil
    import wave

    import pytest
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg not installed")
    from fastapi.testclient import TestClient

    import ayamra_asr.serve as S

    cfg = {"model": {"n_mels": N_MELS, "hidden": 16, "layers": 1, "dropout": 0.0, "cell": "gru"}}
    ckpt = tmp_path / "tiny-run" / "best.pt"
    ckpt.parent.mkdir()
    # The ** passes each model setting as a named argument: RNNCTC(29, n_mels=80, hidden=16, ...).
    tiny_model = RNNCTC(len(VOCAB), **cfg["model"])
    torch.save({"model": tiny_model.state_dict(), "cfg": cfg}, ckpt)
    monkeypatch.setattr(S, "CKPT", ckpt)
    monkeypatch.setattr(S, "MODEL_NAME", "tiny-run")
    monkeypatch.setattr(S, "_model", None)

    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:  # 1 s of 16-bit noise at 44.1 kHz, so ffmpeg resamples
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(44_100)
        w.writeframes((torch.randn(44_100) * 3000).short().numpy().tobytes())

    client = TestClient(S.app)
    r = client.post("/transcribe", files={"audio": ("a.wav", buf.getvalue(), "audio/wav")})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["model"] == "tiny-run" and abs(body["duration_s"] - 1.0) < 0.05
    assert client.post("/transcribe", files={"audio": ("x.wav", b"not audio", "audio/wav")}).status_code == 400

    # Model switching: /models lists the checkpoints folder; only listed ids are accepted.
    monkeypatch.setattr(S, "CHECKPOINTS", tmp_path)
    listed = []
    for m in client.get("/models").json()["models"]:
        listed.append(m["id"])
    assert "tiny-run" in listed and "whisper-small" in listed
    chosen = client.post("/transcribe", files={"audio": ("a.wav", buf.getvalue(), "audio/wav")},
                         data={"model": "tiny-run"})
    assert chosen.status_code == 200 and chosen.json()["model"] == "tiny-run"
    unknown = client.post("/transcribe", files={"audio": ("a.wav", buf.getvalue(), "audio/wav")},
                          data={"model": "../../etc/passwd"})
    assert unknown.status_code == 400

    # Live stream: two bursts of sound with a 1 s pause between them are two phrases.
    def chunks(seconds, loud):
        samples = torch.zeros(int(16_000 * seconds))
        if loud:
            samples = torch.randn(int(16_000 * seconds)) * 0.3
        pieces = []
        for start in range(0, len(samples), 1_600):  # 100 ms pieces, as the browser sends
            pieces.append((samples[start:start + 1_600] * 32767).short().numpy().tobytes())
        return pieces

    origin = {"origin": "http://localhost:5173"}
    with client.websocket_connect("/stream?models=tiny-run", headers=origin) as ws:
        assert ws.receive_json()["type"] == "ready"
        for piece in chunks(1.0, True) + chunks(1.0, False) + chunks(0.8, True):
            ws.send_bytes(piece)
        ws.send_text("end")
        phrases = []
        while True:
            message = ws.receive_json()
            if message["type"] == "phrase":
                phrases.append(message["id"])
            if message["type"] == "done":
                break
    assert phrases == [0, 1]
    with pytest.raises(Exception):  # a page from another site may not use the stream
        with client.websocket_connect("/stream?models=tiny-run", headers={"origin": "http://evil.example"}) as ws:
            ws.receive_json()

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
    data = str(tmp_path / "feats")
    out = str(tmp_path / "ck")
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


def test_spec_augment_masks_without_touching_input():
    from ayamra_asr.train import spec_augment

    x = torch.ones(3, 200, N_MELS)
    y = spec_augment(x, freq_masks=2, freq_width=10, time_masks=2, time_width=20)
    assert y.shape == x.shape and x.min() == 1  # input left alone
    assert 0 < (y == 0).float().mean() < 0.5


def test_eval_writes_report(tmp_path):
    import argparse
    import json

    import ayamra_asr.eval as E
    import ayamra_asr.train as T
    from ayamra_asr.data.prepare import prepare_split

    clips = [{"audio_id": f"c{i}", "transcript": "fever and headache", "country": "GH",
              "domain": "clinical", "accent": "twi",
              "audio": {"array": torch.randn(16_000).numpy(), "sampling_rate": 16_000}}
             for i in range(4)]
    for split in ("train", "dev", "test"):
        prepare_split(clips, str(tmp_path / "feats" / split))
    cfg = {"data": {"max_seconds": 20},
           "model": {"n_mels": N_MELS, "hidden": 16, "layers": 1, "dropout": 0.0, "cell": "gru"},
           "train": {"epochs": 1, "batch_size": 2, "lr": 1e-3, "grad_clip": 400, "num_workers": 0,
                     "spec_augment": {"freq_masks": 1, "freq_width": 5, "time_masks": 1, "time_width": 5}}}
    T.train(cfg, str(tmp_path / "feats"), str(tmp_path / "ck"))

    terms = tmp_path / "terms.txt"
    terms.write_text("fever\nheadache\n")
    out = tmp_path / "eval"
    report = E.main(argparse.Namespace(
        ckpt=str(tmp_path / "ck" / "best.pt"), data=str(tmp_path / "feats"), split="test",
        out=str(out), terms=str(terms), lm=None, beam=False, alpha=0.5, beta=1.0, tune=False))
    assert report["n_clips"] == 4 and 0 <= report["cer"]
    assert report["wer_by"]["domain"]["clinical"]["n"] == 4
    assert json.loads((out / "report.json").read_text())["decoding"] == "greedy"
    assert len((out / "predictions.jsonl").read_text().splitlines()) == 4
    assert (out / "worst50.csv").exists()
