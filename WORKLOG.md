# Worklog: Ayamra dictation (ICS554 NLP PROSIT 3, Group 3)

Handoff notes for whoever picks up infra/serving next (Eugene, or an agent working for him).
Last updated 2026-12-02.

## Ground rules

- Commit as `Eugene.Dev <53116067+eugene-sew@users.noreply.github.com>` only. No `Co-Authored-By`,
  `Claude-Session` or "Generated with" lines. Never invent emails.
- Branch, don't push to `main` (CONTRIBUTING.md). Run `pytest` before pushing.
- Never commit audio, features or checkpoints.
- `data/text.py` and `data/features.py` are shared contracts: changing them invalidates checkpoints.
- Respect file ownership (README roles table). Changes to someone else's files go in a separate
  PR that they review.

## Decisions

- **Compute: Google Colab only** (Pro plan, ~200 compute units). Modal and the AWS EC2 fallback
  were dropped on 2026-12-02 (Modal needed a payment method; the AWS GPU quota was 0).
- **Storage: the team Drive folder `ayamra/`** (Eugene's Drive, 224 GB free). Features as one tar
  per split; checkpoints and logs per run.
- **Serving: local FastAPI on a laptop CPU** (`src/ayamra_asr/serve.py`), with ffmpeg decoding.
- **Dataset: `evie-8/afrispeech-200`**, the lecturer-approved open Parquet copy (no login, no loading script).

## State

- Features done: 67,364 clips / 200 h / 12 GB on Drive (`features/full_{train,dev,test}.tar`).
- `bigru-v1` done 2026-12-02 06:38: **dev WER 0.603** (greedy, no LM), 30 epochs on a Colab A100 (~2.8 h,
  ~23 units). Overfits (train loss ~0.1, dev flat from epoch 21). `best.pt` in `ayamra/checkpoints/bigru-v1/` and
  locally in `checkpoints/bigru-v1/` (git-ignored). Behind `serve.py` on a laptop CPU: ~100 ms per 5 s clip.
- PRs (merge in this order):
  1. `data/prepare-cli`: `python -m ayamra_asr.data.prepare` (parallel `--workers`). For Henry K.
  2. `model/train-resume-v2`: resume from `last.pt` after a disconnect. For Henry O.
  3. `infra/colab`: removes `modal_app/`, adds `docs/colab.md`, local `serve.py`, this worklog.

## Colab lessons (cost us two runtimes)

- An idle kernel gets the runtime reclaimed and the disk wiped. Jobs started over `colab ssh`/`nohup`
  don't count as activity. Run long work with `colab exec -f cell.sh` (first line `%%bash`).
- `colab drivemount` needs a person to approve it: have Eugene mount right after `colab new`,
  before any other work.
- A100/H100/L4 are often unavailable; fall back in that order, T4 last.
- `%%bash` cell output only appears when the cell ends: `tee` logs to Drive and read them over
  `colab ssh -i <key>` (the CLI needs a key; a temp key works).
- Prep with `--workers 11` takes ~5 min; don't do CPU-only work on an A100 if you can avoid it.

## Next

1. When `bigru-v1` finishes: record the final dev WER in `docs/experiments.md`, download `best.pt`,
   run `serve.py` against it, measure CPU latency.
2. Build `web/` (Vite + React + TS) against `serve.py`; contract in `web/README.md`.
3. Share the Drive `ayamra/` folder with the team (Drive → Share; they add a shortcut to My Drive).
4. Open issues found: 8.8% of train clips are over `max_seconds: 20` (Henry K / Henry O);
   the dataset is ordered by accent, so `--subset ghana` streams a lot before it finds Ghanaian clips.
5. Liza: Whisper baseline and `eval.py` not started yet; features on Drive are ready for her.
