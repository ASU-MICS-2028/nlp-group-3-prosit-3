"""Transcription API for the dictation UI.

Owner: Interface & Deployment Lead.

    modal serve modal_app/serve.py     # dev URL, hot reload
    modal deploy modal_app/serve.py    # stable URL for the demo

POST /transcribe  (multipart, field "audio": wav/webm/m4a)
  -> {"text": str, "model": str, "duration_s": float, "latency_ms": int}
GET  /health
"""

import os

import modal

from common import VOL_PATH, app, image, volume

RUN_NAME = os.environ.get("AYAMRA_RUN", "bigru-v1")


@app.cls(image=image, volumes={VOL_PATH: volume}, gpu="T4", scaledown_window=300)
class Transcriber:
    @modal.enter()
    def load(self):
        import torch

        from ayamra_asr.data.text import VOCAB
        from ayamra_asr.models.rnn_ctc import RNNCTC

        ckpt = torch.load(f"{VOL_PATH}/checkpoints/{RUN_NAME}/best.pt", map_location="cuda")
        self.model = RNNCTC(len(VOCAB), **ckpt["cfg"]["model"]).cuda().eval()
        self.model.load_state_dict(ckpt["model"])

    @modal.asgi_app()
    def web(self):
        import io
        import time

        import torch
        import torchaudio
        from fastapi import FastAPI, File, UploadFile
        from fastapi.middleware.cors import CORSMiddleware

        from ayamra_asr.data.features import log_mel
        from ayamra_asr.decode import greedy_decode

        api = FastAPI(title="Ayamra dictation")
        # TODO(interface lead): restrict origins to the deployed UI URL.
        api.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

        @api.get("/health")
        def health():
            return {"ok": True, "model": RUN_NAME}

        @api.post("/transcribe")
        async def transcribe(audio: UploadFile = File(...)):
            t0 = time.time()
            wav, sr = torchaudio.load(io.BytesIO(await audio.read()))
            feats = log_mel(wav, sr).unsqueeze(0).cuda()
            with torch.no_grad():
                lp, ol = self.model(feats, torch.tensor([feats.shape[1]], device="cuda"))
            return {"text": greedy_decode(lp.cpu(), ol.cpu())[0], "model": RUN_NAME,
                    "duration_s": wav.shape[-1] / sr, "latency_ms": int((time.time() - t0) * 1000)}

        return api

