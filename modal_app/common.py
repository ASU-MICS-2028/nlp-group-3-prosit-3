"""Shared Modal objects: one app, one image, one Volume.

Owner: shared (set up once; every role imports from here).

One-time setup per member:
    pip install modal && modal setup
    modal secret create huggingface HF_TOKEN=hf_xxx   # after accepting the
                                                      # AfriSpeech-200 terms on HF

Volume layout (/vol):
    /vol/hf_cache/                 Hugging Face download cache
    /vol/features/<split>/...      log-mel shards + manifest.jsonl (see dataset.py)
    /vol/checkpoints/<run_name>/   best.pt, last.pt, history.json
    /vol/eval/<run_name>/          per-group WER reports
"""

import modal

APP_NAME = "ayamra-asr"
VOL_PATH = "/vol"

app = modal.App(APP_NAME)
volume = modal.Volume.from_name("ayamra-asr-data", create_if_missing=True)
hf_secret = modal.Secret.from_name("huggingface")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg", "libsndfile1")
    .pip_install_from_requirements("requirements.txt")
    .env({"HF_HOME": f"{VOL_PATH}/hf_cache"})
    .add_local_python_source("ayamra_asr")
)
