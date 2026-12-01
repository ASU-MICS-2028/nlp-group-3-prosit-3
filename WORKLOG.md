# Worklog: Ayamra dictation (ICS554 NLP PROSIT 3, Group 3)

Handoff for continuing in Claude Code. Last updated 2026-12-01 14:45 GMT.

## Ground rules for any agent working here

- Commit as `Eugene.Dev <53116067+eugene-sew@users.noreply.github.com>` only.
  **No** `Co-Authored-By`, `Claude-Session` or "Generated with Claude Code" lines. Never invent emails.
- Branch, don't push to `main` (see CONTRIBUTING.md). Run `pytest` before pushing.
- Never commit audio, features or checkpoints (`.gitignore` covers `data/`, `checkpoints/`, `*.pt`).
- `src/ayamra_asr/data/text.py` and `data/features.py` are shared contracts: changing them invalidates checkpoints.

## The project

Ayamra hospitals want doctors to dictate notes. Brief: build an RNN speech recogniser on
AfriSpeech-200 (~200 h, 120 accents, 13 countries, ~60 GB, gated on HF, **CC BY-NC-SA: non-commercial**)
and explain it. Plan: BiGRU + CTC from scratch, Whisper-small fine-tune as the baseline, dictation UI demo,
report with per-accent/domain WER and medical-term recall.

Team (roles in README.md; roles 1–3 were proposed, the team may swap them):
| Role | Owner |
|---|---|
| Data & Features | Henry Kofi Brandoh (brandohhenry@gmail.com) |
| RNN Modeling | Henry Olletey (henry.olletey@gmail.com) |
| Baseline & Evaluation | Liza Aikins (lizamimi7@gmail.com) |
| Interface & Deployment | Eugene (eugene-sew): UI + serving + infra |

## Repo state: github.com/ASU-MICS-2028/nlp-group-3-prosit-3

- `main` @ `1ef088e`: scaffold + roles README.
- `infra/modal-setup` @ `f6fc7d7` (**not merged**, PR not opened yet):
  - `modal_app/smoke.py`: checks Volume, HF secret, dataset access, feature pipeline on 3 clips
  - `modal_app/prepare_data.py`: `--name`, `--country`, `--limit`; splits run in parallel via `starmap`
  - `modal_app/train.py`: `--features <name>` selects the feature set
  - `modal_app/common.py`: `add_local_python_source("ayamra_asr", "common")` (needed on Modal 1.x)
  - `docs/modal_setup.md`: owner/member setup, seat limits, first jobs
  - `scripts/ec2_gpu.sh`: EC2 GPU helper (see below)
  - Open the PR: https://github.com/ASU-MICS-2028/nlp-group-3-prosit-3/pull/new/infra/modal-setup

Verified: `pytest` passes (4 tests, CPU). Every Modal script imports cleanly under modal 1.7.0.
`bash -n` and shellcheck pass on `ec2_gpu.sh`.
**Never run for real:** any Modal job, `serve.py`, `prepare_data.py` against HF, `ec2_gpu.sh` against AWS.

### Code map
```
src/ayamra_asr/data/text.py       normalize(), char vocab (blank=0)        tested
src/ayamra_asr/data/features.py   16 kHz mono -> 80-dim log-mel, 100 fps   tested
src/ayamra_asr/data/dataset.py    FeatureDataset (manifest.jsonl + feats/*.pt), CTC collate
src/ayamra_asr/models/rnn_ctc.py  2x conv (time /4) + BiGRU/LSTM + linear; ctc_loss   tested
src/ayamra_asr/train.py           AdamW + OneCycle, dev WER each epoch, best.pt/last.pt
src/ayamra_asr/decode.py          greedy CTC (beam + KenLM is a TODO)
src/ayamra_asr/metrics.py         wer, cer, wer_by(group), term_recall    tested
configs/rnn_base.yaml, configs/medical_terms.txt
web/README.md                     UI plan + API contract (no UI code yet)
```

## Compute: where things stand

### Modal (preferred: blocked on a payment method)
- Workspace: `eugene-sew` (personal, Starter, $1 credit). 1 member, 2 seats free.
- **Blocker:** Modal requires a payment method before inviting members, and to unlock the full $30/month.
  Eugene must add it: modal.com → Settings → Members → "Add a payment method".
- Then: invite both Henrys (confirm their Modal emails), set Usage limit to $30/month,
  accept AfriSpeech-200 terms on HF, create a read token, run `modal secret create huggingface HF_TOKEN=hf_...`.
- Starter = 3 seats for 4 people: Liza runs jobs via Henry O's account until a seat frees.
- Modal's academic credit programme may be paused; check modal.com/pricing.

### AWS EC2 fallback (profile `ashesi-dev`, region us-east-1)
`scripts/ec2_gpu.sh` (env: `AWS_PROFILE`, `AWS_REGION`, `TYPE`, `DISK_GB`, `SPOT`, `IDLE_MIN`):
- `check`: identity, G/VT vCPU quotas (on-demand L-DB2E81BA, spot L-3819A6DF), AZ offerings, DLAMI. Read-only.
- `launch`: key pair `~/.ssh/ayamra-asr-gpu.pem`, SG with SSH from current IP only,
  `g6.xlarge` (L4 24 GB, ~$0.80/h), 150 GB gp3, "Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 22.04)",
  shutdown behaviour = stop, cron auto-stop after 60 idle min (no SSH session and no python process). Asks y/N.
- `status | ssh | stop | start | terminate`.
- Alternatives: g4dn.xlarge (T4 16 GB, ~$0.53/h), g5.xlarge (A10G 24 GB, ~$1.01/h). `SPOT=1` is roughly half price but can be reclaimed.

## Next steps (in order)

1. **AWS:** `AWS_PROFILE=ashesi-dev ./scripts/ec2_gpu.sh check`. If the on-demand G/VT quota is < 4, request an increase
   (Service Quotas → EC2 → "Running On-Demand G and VT instances" → 8) and use Modal meanwhile.
2. If the quota is OK: `./scripts/ec2_gpu.sh launch`, then on the box:
   ```bash
   nvidia-smi
   git clone -b infra/modal-setup https://github.com/ASU-MICS-2028/nlp-group-3-prosit-3 && cd nlp-group-3-prosit-3
   python3 -m venv .venv && source .venv/bin/activate
   pip install -r requirements.txt && pip install -e . && pytest
   huggingface-cli login            # token whose account accepted the AfriSpeech terms
   ```
   There is no EC2 data-prep script yet. `modal_app/prepare_data.py`'s `process_split` body is plain Python:
   factor it into `src/ayamra_asr/data/prepare.py` (write to `data/features/<name>/<split>/`) and call it from
   both Modal and a local CLI. Then `python -m ayamra_asr.train --data data/features/<name> --out checkpoints/<run>`.
3. Merge `infra/modal-setup` once reviewed. Finish the Modal setup above when the card is added.
4. Data lead's first job: tiny set (`--limit 200`), then the Ghana subset (`--country GH`).
5. Eugene's UI work (`web/`): Vite + React + TS. Build against a mock `/transcribe` first (contract in `web/README.md`).

## Known risks / gotchas

- AfriSpeech-200 uses a loading script: keep `datasets<4` and `trust_remote_code=True`. If it breaks, look for a parquet branch.
- The dataset card lists 61.9 GB but its usage section says ~120 GB. Stream; don't download everything.
- First real run of `smoke.py` / `prepare_data.py` is the true test: dataset field names, empty audio, sample rates.
- `serve.py` loads `/vol/checkpoints/$AYAMRA_RUN/best.pt` on a T4 and has open CORS (lock it down before the demo).
- GitHub's contributor sidebar briefly showed a stray `eugene` user from an early commit with a placeholder email.
  The history was rewritten and is clean; if the sidebar is still stale, recreate the repo or ask GitHub Support.
