"""Transcription API for the dictation UI. Owner: Interface & Deployment Lead.

Runs on a laptop CPU (the BiGRU is small enough) or a GPU if present:

    AYAMRA_CKPT=checkpoints/bigru-v1/best.pt uvicorn ayamra_asr.serve:app --port 8000

POST /transcribe  (multipart, field "audio": wav/webm/ogg/m4a; decoded by ffmpeg;
                   optional field "model": one of the ids from GET /models)
  -> {"text": str, "model": str, "duration_s": float, "latency_ms": int}
GET  /health      -> {"ok": true, "model": str}   (the default model)
GET  /models      -> {"default": str, "models": [{"id": str, "kind": "rnn" | "whisper"}]}

Models: every checkpoints/<name>/best.pt (BiGRU-CTC) and every checkpoints/<name>/ holding a
saved Whisper model (config.json + model.safetensors), plus zero-shot "whisper-small" from
Hugging Face. Whisper needs the `transformers` package. Each model loads on first use.

AYAMRA_CKPT: the default model's checkpoint. AYAMRA_CHECKPOINTS: the folder to scan.
AYAMRA_ORIGINS: comma-separated origins allowed by CORS (default: the Vite dev server).
"""

from __future__ import annotations

import asyncio
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from .data.features import SAMPLE_RATE, log_mel
from .data.text import VOCAB
from .decode import greedy_decode
from .models.rnn_ctc import RNNCTC

CKPT = Path(os.environ.get("AYAMRA_CKPT", "checkpoints/bigru-v1/best.pt"))
MODEL_NAME = CKPT.parent.name
CHECKPOINTS = Path(os.environ.get("AYAMRA_CHECKPOINTS", "checkpoints"))
ZERO_SHOT = {"whisper-small": "openai/whisper-small"}  # id -> Hugging Face name, no training
ORIGINS = os.environ.get("AYAMRA_ORIGINS", "http://localhost:5173").split(",")
MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # ~25 min of opus; a dictation is a few minutes at most

device = "cuda" if torch.cuda.is_available() else "cpu"
_model: RNNCTC | None = None
_whisper = {}  # model id -> loaded Whisper pipeline


def get_model() -> RNNCTC:
    global _model
    if _model is None:  # load on first request so the app starts even before a checkpoint exists
        ck = torch.load(CKPT, map_location=device)
        model_settings = ck["cfg"]["model"]  # e.g. {"hidden": 512, "layers": 4, ...}
        # The ** passes each setting as a named argument: RNNCTC(29, hidden=512, layers=4, ...).
        _model = RNNCTC(len(VOCAB), **model_settings)
        _model = _model.to(device)
        _model = _model.eval()
        _model.load_state_dict(ck["model"])
    return _model


def list_models() -> dict:
    """Model id -> (kind, where it is). Only models listed here can be requested."""
    found = {MODEL_NAME: ("rnn", CKPT)}
    if CHECKPOINTS.is_dir():
        for folder in sorted(CHECKPOINTS.iterdir()):
            if (folder / "best.pt").exists():
                found[folder.name] = ("rnn", folder / "best.pt")
            elif (folder / "config.json").exists() and (folder / "model.safetensors").exists():
                found[folder.name] = ("whisper", str(folder))
    for model_id, hub_name in ZERO_SHOT.items():
        found[model_id] = ("whisper", hub_name)
    return found


_rnns = {}  # model id -> loaded BiGRU-CTC, for RNNs other than the default


def get_rnn(model_id: str, path: Path) -> RNNCTC:
    if model_id == MODEL_NAME:
        return get_model()
    if model_id not in _rnns:
        ck = torch.load(path, map_location=device)
        model_settings = ck["cfg"]["model"]
        # The ** passes each setting as a named argument, as in get_model().
        rnn = RNNCTC(len(VOCAB), **model_settings)
        rnn = rnn.to(device)
        rnn = rnn.eval()
        rnn.load_state_dict(ck["model"])
        _rnns[model_id] = rnn
    return _rnns[model_id]


def get_whisper(model_id: str, where: str):
    """Whisper with the same settings as the evaluation: greedy, English, 30 s chunks."""
    if model_id not in _whisper:
        from transformers import pipeline  # imported here so RNN-only servers don't need it
        # float32: weights saved in float16 would be slow (or fail) on a CPU
        _whisper[model_id] = pipeline("automatic-speech-recognition", model=where, dtype=torch.float32,
                                      device=device, chunk_length_s=30)
    return _whisper[model_id]


def run_rnn(rnn: RNNCTC, wav: torch.Tensor) -> str:
    feats = log_mel(wav, SAMPLE_RATE).unsqueeze(0).to(device)
    with torch.no_grad():
        lp, ol = rnn(feats, torch.tensor([feats.shape[1]], device=device))
    return greedy_decode(lp.cpu(), ol.cpu())[0]


def run_whisper(asr, wav: torch.Tensor) -> str:
    result = asr({"raw": wav.numpy(), "sampling_rate": SAMPLE_RATE},
                 generate_kwargs={"language": "english", "task": "transcribe"})
    return result["text"].strip()


def decode_audio(data: bytes) -> torch.Tensor:
    """Any container/codec ffmpeg understands -> mono float32 at 16 kHz."""
    proc = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", "pipe:0", "-f", "f32le", "-ac", "1",
         "-ar", str(SAMPLE_RATE), "pipe:1"],
        input=data, capture_output=True, check=False)
    if proc.returncode != 0 or not proc.stdout:
        raise HTTPException(400, "could not decode audio")
    return torch.from_numpy(np.frombuffer(proc.stdout, dtype=np.float32).copy())


app = FastAPI(title="Ayamra dictation")
app.add_middleware(CORSMiddleware, allow_origins=ORIGINS, allow_methods=["GET", "POST"],
                   allow_headers=["*"])


@app.get("/health")
def health():
    return {"ok": CKPT.exists(), "model": MODEL_NAME}


@app.get("/models")
def models():
    entries = []
    for model_id, (kind, _) in list_models().items():
        entries.append({"id": model_id, "kind": kind})
    return {"default": MODEL_NAME, "models": entries}


@app.post("/transcribe")
async def transcribe(audio: UploadFile = File(...), model: str | None = Form(None)):
    t0 = time.time()
    if model is None:  # no choice sent: use the default model
        model = MODEL_NAME
    available = list_models()
    if model not in available:  # only known ids, never a path from the request
        raise HTTPException(400, "unknown model")
    data = await audio.read()
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "audio too large")
    wav = decode_audio(data)
    if wav.numel() < SAMPLE_RATE // 10:
        raise HTTPException(400, "audio too short")
    kind, where = available[model]
    if kind == "rnn":
        text = run_rnn(get_rnn(model, where), wav)
    else:
        text = run_whisper(get_whisper(model, where), wav)
    return {"text": text, "model": model,
            "duration_s": round(wav.numel() / SAMPLE_RATE, 2),
            "latency_ms": int((time.time() - t0) * 1000)}


# ---------------------------------------------------------------------------------------------
# Live comparison: WS /stream?models=a,b,c
#
# The browser sends 16 kHz mono audio as little-endian int16 chunks (about 100 ms each) and the
# text "end" when the speaker stops. The server cuts the audio into phrases at pauses and sends
# every phrase to each chosen model. Messages to the browser (JSON):
#   {"type": "ready", "models": [...]}                     models loaded, start speaking
#   {"type": "draft", "id": n, "model": m, "text": t}      rough RNN text while phrase n is spoken
#   {"type": "phrase", "id": n, "model": m, "text": t, "audio_s": s, "latency_ms": ms}
#   {"type": "done"}                                       every phrase has been transcribed
#   {"type": "error", "message": t}
# ---------------------------------------------------------------------------------------------

MAX_STREAM_MODELS = 4
MAX_STREAM_SECONDS = 15 * 60  # one session; a dictation is a few minutes
PAUSE_SECONDS = 0.6  # this much quiet after speech ends a phrase
MAX_PHRASE_SECONDS = 20  # cut long phrases so text keeps arriving
MIN_PHRASE_SECONDS = 0.3  # ignore clicks and coughs
DRAFT_EVERY_SECONDS = 0.5
# ponytail: fixed loudness threshold (browser auto-gain is on); use a real voice-activity
# detector (e.g. Silero VAD) if noisy wards cut phrases in the wrong places.
SPEECH_RMS = 0.01


def load(model_id: str, kind: str, where):
    if kind == "rnn":
        return get_rnn(model_id, where)
    return get_whisper(model_id, where)


def run(kind: str, model, wav: torch.Tensor) -> str:
    if kind == "rnn":
        return run_rnn(model, wav)
    return run_whisper(model, wav)


@app.websocket("/stream")
async def stream(ws: WebSocket):
    # Browsers do not apply CORS to WebSockets, so check the page's origin here.
    if ws.headers.get("origin") not in ORIGINS:
        await ws.close(code=1008)
        return
    await ws.accept()
    send_lock = asyncio.Lock()  # one message at a time on the socket

    async def send(message: dict):
        async with send_lock:
            await ws.send_json(message)

    available = list_models()
    chosen = []
    for model_id in ws.query_params.get("models", "").split(","):
        if model_id and model_id not in chosen:
            chosen.append(model_id)
    if not chosen or len(chosen) > MAX_STREAM_MODELS:
        await send({"type": "error", "message": f"choose 1 to {MAX_STREAM_MODELS} models"})
        await ws.close()
        return
    for model_id in chosen:
        if model_id not in available:  # only known ids, never a path from the request
            await send({"type": "error", "message": f"unknown model {model_id}"})
            await ws.close()
            return

    loaded = {}
    for model_id in chosen:
        kind, where = available[model_id]
        loaded[model_id] = (kind, await asyncio.to_thread(load, model_id, kind, where))
    draft_model = None
    for model_id in chosen:
        if loaded[model_id][0] == "rnn":
            draft_model = model_id  # the fast model gives the live draft
            break
    await send({"type": "ready", "models": chosen})

    model_locks = {}  # each model transcribes its phrases one at a time, in order
    for model_id in chosen:
        model_locks[model_id] = asyncio.Lock()
    jobs = []

    async def transcribe_phrase(phrase_id: int, model_id: str, wav: torch.Tensor):
        kind, model = loaded[model_id]
        async with model_locks[model_id]:
            t0 = time.time()
            text = await asyncio.to_thread(run, kind, model, wav)
            latency = int((time.time() - t0) * 1000)
        await send({"type": "phrase", "id": phrase_id, "model": model_id, "text": text,
                    "audio_s": round(wav.numel() / SAMPLE_RATE, 2), "latency_ms": latency})

    def finish_phrase(phrase_id: int, pieces: list):
        wav = torch.from_numpy(np.concatenate(pieces))
        if wav.numel() < MIN_PHRASE_SECONDS * SAMPLE_RATE:
            return
        for model_id in chosen:
            jobs.append(asyncio.create_task(transcribe_phrase(phrase_id, model_id, wav)))

    pieces = []  # audio of the phrase being spoken
    phrase_id = 0
    heard_speech = False
    quiet = 0  # samples of quiet since the last speech
    since_draft = 0
    total = 0
    try:
        while True:
            message = await ws.receive()
            if message["type"] == "websocket.disconnect":
                break
            if message.get("text") == "end":
                if heard_speech:
                    finish_phrase(phrase_id, pieces)
                break
            data = message.get("bytes")
            if not data:
                continue
            chunk = np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768
            total += len(chunk)
            if total > MAX_STREAM_SECONDS * SAMPLE_RATE:
                await send({"type": "error", "message": "session too long"})
                break
            is_speech = float(np.sqrt(np.mean(chunk ** 2))) > SPEECH_RMS
            if is_speech:
                heard_speech = True
                quiet = 0
            else:
                quiet += len(chunk)
            if not heard_speech:
                pieces = [chunk]  # keep only the latest quiet chunk, so a word's start is not cut
                continue
            pieces.append(chunk)
            since_draft += len(chunk)
            length = sum(len(p) for p in pieces)
            if quiet >= PAUSE_SECONDS * SAMPLE_RATE or length >= MAX_PHRASE_SECONDS * SAMPLE_RATE:
                finish_phrase(phrase_id, pieces)
                phrase_id += 1
                pieces = []
                heard_speech = False
                quiet = 0
                since_draft = 0
            elif draft_model is not None and since_draft >= DRAFT_EVERY_SECONDS * SAMPLE_RATE:
                since_draft = 0
                wav = torch.from_numpy(np.concatenate(pieces))
                text = await asyncio.to_thread(run_rnn, loaded[draft_model][1], wav)
                await send({"type": "draft", "id": phrase_id, "model": draft_model, "text": text})
        if jobs:
            await asyncio.gather(*jobs)
        await send({"type": "done"})
        await ws.close()
    except WebSocketDisconnect:
        for job in jobs:
            job.cancel()
