# Training on Google Colab

All GPU work (data prep, training, evaluation, the Whisper baseline) runs on Colab.
Everything that must survive lives in the shared Google Drive folder `ayamra/`.

## What is already on Drive

```
MyDrive/ayamra/
  features/full_train.tar   57,819 clips, 172.9 h   (10.2 GB)
  features/full_dev.tar      3,227 clips,   8.7 h   (0.5 GB)
  features/full_test.tar     6,318 clips,  18.6 h   (1.1 GB)
  checkpoints/<run>/        best.pt, last.pt, history.json, train.log
```

The features come from `python -m ayamra_asr.data.prepare --subset all --workers 11 --name full`.
You do not need to rebuild them; untar them (step 3 below).

**Getting access:** Eugene shares the `ayamra` folder with you. In Drive, open
"Shared with me", right-click `ayamra` → *Organise → Add shortcut* → *My Drive*. It then appears
at `/content/drive/MyDrive/ayamra` on your runtime, the same path as in these instructions.

## The two rules that cost us runtimes

1. **A runtime with an idle kernel gets reclaimed, and its disk is wiped.** Keep anything you need
   on Drive, and start the next long step right after the previous one finishes. Background jobs
   started from a terminal (`nohup`, `colab ssh`) do not count as activity.
2. **Mount Drive first**, before anything else, then do the work.

Stop the runtime when you are done: it bills by the hour whether it is busy or not.

| GPU | Units/hour (Pro) | Use it for |
|---|---|---|
| T4 16 GB | ~1.2 | smoke tests, decoding experiments |
| L4 24 GB | ~2.3 | most training runs |
| A100 40 GB | ~8.2 | long full-data runs; BiGRU base config is ~6 min/epoch |

Availability changes by the hour; if one is unavailable, try the next.

## Steps (browser notebook or the `colab` CLI)

Each step is one notebook cell. With the CLI (`uv tool install google-colab-cli`, then
`colab usage` once to log in), save the cell to a file and run `colab exec -s ayamra -f cell.sh`.

**1. Runtime + Drive.** Browser: *Runtime → Change runtime type → GPU*, then run
`from google.colab import drive; drive.mount('/content/drive')`.
CLI: `colab new -s ayamra --gpu A100`, then `colab drivemount -s ayamra` (it asks you to approve).

**2. Code.**

```bash
%%bash
git clone https://github.com/ASU-MICS-2028/nlp-group-3-prosit-3 /content/ayamra
cd /content/ayamra && pip install -q "datasets>=2.19,<4" jiwer pyyaml && pip install -q --no-deps -e .
```

(Colab already has torch and torchaudio; installing them again wastes minutes.)

**3. Features to local disk** (reading thousands of small files straight from Drive is slow):

```bash
%%bash
mkdir -p /content/ayamra/data/features && cd /content/ayamra/data/features
for s in train dev test; do tar xf /content/drive/MyDrive/ayamra/features/full_$s.tar; done
wc -l full/*/manifest.jsonl
```

**4. Train**, with checkpoints and the log on Drive:

```bash
%%bash
cd /content/ayamra
OUT=/content/drive/MyDrive/ayamra/checkpoints/my-run
mkdir -p $OUT
python -u -m ayamra_asr.train --config configs/rnn_base.yaml --data data/features/full --out $OUT \
  2>&1 | tee -a $OUT/train.log
```

If the runtime disconnects, repeat steps 1–3 and rerun step 4 with the same `--out`: training
resumes from the last finished epoch. Use a new `--out` name for every new experiment, and log it in
`docs/experiments.md`.

**5. Watch progress** from your laptop: open `ayamra/checkpoints/my-run/train.log` in Drive, or
with the CLI: `colab ssh -s ayamra -- tail -5 /content/drive/MyDrive/ayamra/checkpoints/my-run/train.log`.

**6. Stop:** *Runtime → Disconnect and delete runtime*, or `colab stop -s ayamra`.

## Serving the demo

The API runs on a laptop (CPU is fine for this model). Download a `best.pt` from Drive, then:

```bash
brew install ffmpeg            # or apt install ffmpeg; decodes the browser's webm/opus
AYAMRA_CKPT=checkpoints/bigru-v1/best.pt uvicorn ayamra_asr.serve:app --port 8000
```

The UI's `VITE_API_URL` points at `http://localhost:8000`. See `web/README.md` for the API contract.
