"""Transcription API for the dictation UI. Owner: Interface & Deployment Lead.

Runs on a laptop CPU (the BiGRU is small enough) or a GPU if present:

    AYAMRA_CKPT=checkpoints/bigru-v1/best.pt uvicorn ayamra_asr.serve:app --port 8000

POST /transcribe  (multipart, field "audio": wav/webm/ogg/m4a; decoded by ffmpeg)
  -> {"text": str, "model": str, "duration_s": float, "latency_ms": int}
GET  /health      -> {"ok": true, "model": str}

AYAMRA_ORIGINS: comma-separated origins allowed by CORS (default: the Vite dev server).
"""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from .data.features import SAMPLE_RATE, log_mel
from .data.text import VOCAB
from .decode import greedy_decode
from .models.rnn_ctc import RNNCTC

CKPT = Path(os.environ.get("AYAMRA_CKPT", "checkpoints/bigru-v1/best.pt"))
MODEL_NAME = CKPT.parent.name
ORIGINS = os.environ.get("AYAMRA_ORIGINS", "http://localhost:5173").split(",")
MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # ~25 min of opus; a dictation is a few minutes at most

device = "cuda" if torch.cuda.is_available() else "cpu"
_model: RNNCTC | None = None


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


@app.post("/transcribe")
async def transcribe(audio: UploadFile = File(...)):
    t0 = time.time()
    data = await audio.read()
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "audio too large")
    wav = decode_audio(data)
    if wav.numel() < SAMPLE_RATE // 10:
        raise HTTPException(400, "audio too short")
    feats = log_mel(wav, SAMPLE_RATE).unsqueeze(0).to(device)
    with torch.no_grad():
        lp, ol = get_model()(feats, torch.tensor([feats.shape[1]], device=device))
    return {"text": greedy_decode(lp.cpu(), ol.cpu())[0], "model": MODEL_NAME,
            "duration_s": round(wav.numel() / SAMPLE_RATE, 2),
            "latency_ms": int((time.time() - t0) * 1000)}
