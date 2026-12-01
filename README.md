# Ayamra Clinical Dictation: PROSIT 3 (ICS554 NLP, Group 3)

Ayamra, a network of hospitals across major African cities, wants doctors to **dictate
clinical notes instead of typing them**. A consultant recommended a **recurrent neural
network (RNN)** trained on **[AfriSpeech-200](https://huggingface.co/datasets/intronhealth/afrispeech-200)**.

> **Dataset we use:** the official AfriSpeech-200 is gated (access requests take days), so with the
> lecturer's approval we use the open Parquet copy **[evie-8/afrispeech-200](https://huggingface.co/datasets/evie-8/afrispeech-200)**
> (~67k clips; `train` / `dev` / `test` splits). We still cite the original paper (Olatunji et al., 2023).
We are the AI technologists hired to build the system **and help Ayamra understand it**.

## What we are delivering

1. **An RNN speech recogniser**: conv front end + bidirectional GRU + CTC, trained from scratch on AfriSpeech-200.
2. **A pretrained baseline** (Whisper-small fine-tuned on the same data) and an honest head-to-head comparison.
3. **A working dictation demo**: record, transcribe, review and edit, sign.
4. **A report for Ayamra**: how RNNs and CTC work in plain language, results by accent / country / domain,
   medical-term accuracy, cost, and the deployment risks (dataset licence, patient privacy).

### Success measures

| Measure | Why it matters |
|---|---|
| WER overall, and split by clinical vs general | Headline accuracy |
| WER by country, accent, gender | ~68% of clips are Nigerian; Ayamra serves many cities |
| Medical-term recall (`configs/medical_terms.txt`) | "15 mg" vs "50 mg" is a patient-safety issue |
| Latency per request | Doctors won't wait |
| Training + serving cost on Modal | Ayamra needs a budget |

### Things Ayamra must hear early

- **Licence**: AfriSpeech-200 is **CC BY-NC-SA 4.0 (non-commercial)**. A research prototype is fine.
  A production system in a paying hospital network needs permission from Intron Health or legal advice.
- **Privacy**: real dictations are health data (Ghana Data Protection Act, Nigeria NDPA, Kenya DPA).
  The production hosting choice follows from that. Modal is for our prototype on public data.
- **RNNs are no longer state of the art** for ASR. We build the RNN as asked and show the evidence.

---

## Team roles

Four roles, one owner each. Everyone reviews everyone else's PRs, and everyone writes their own
section of the final report.

| # | Role | Owner | Branch prefix | Owns |
|---|---|---|---|---|
| 1 | Data & Features Lead | Henry Kofi Brandoh | `data/` | `src/ayamra_asr/data/`, `modal_app/prepare_data.py` |
| 2 | RNN Modeling Lead | Henry Olletey | `model/` | `src/ayamra_asr/models/`, `train.py`, `decode.py`, `modal_app/train.py`, `configs/` |
| 3 | Baseline & Evaluation Lead | Liza Aikins | `eval/` | `src/ayamra_asr/metrics.py`, `baselines/`, `docs/experiments.md`, the report |
| 4 | Interface & Deployment Lead | Eugene Sewor | `ui/` | `web/`, `modal_app/serve.py`, `modal_app/common.py`, the demo |

> Roles 1–3 are a proposed split. Swap them at the first meeting if someone prefers a different role.

### 1. Data & Features Lead

**Goal:** turn ~60 GB of 44.1 kHz audio into clean ~10 GB log-mel feature shards in the Modal
Volume that everyone else trains and evaluates on.

**Steps**
1. Create the `huggingface` Modal secret (see `modal_app/common.py`). The open copy
   `evie-8/afrispeech-200` needs no terms to accept; the token just avoids download rate limits.
2. Explore the data in a notebook (`notebooks/01_explore.ipynb`): clips per country / accent / domain,
   duration histogram, transcript quirks (numbers, units, abbreviations, punctuation). Share the plots.
3. Improve `normalize()` in `data/text.py`. Verbalise numbers and units properly
   ("15mg" → "fifteen milligrams"), handle common abbreviations, and add a test for each rule.
4. Build a **small subset first** (Ghanaian accents, or ~5 h stratified). Run `prepare_data.py` on it
   and confirm the manifest and feature files look right.
5. Scale to the full dataset with parallel `.map()` over shards. Log hours processed, clips dropped, GB on disk.
6. Write a **data card** (`docs/data_card.md`): sources, splits (by speaker), demographics,
   imbalance, licence, known issues.

**Done when:** `/vol/features/{train,dev,test}` exist with manifests, the subset is ready by end of
week 1, and the data card is written.

**Hands off to:** Modeling Lead (features), Evaluation Lead (metadata for per-group WER).

### 2. RNN Modeling Lead

**Goal:** a trained BiGRU-CTC model with the best dev WER we can reach, and a plain-language
explanation of how it works.

**Steps**
1. Read up on the model in `models/rnn_ctc.py` (DeepSpeech 2 paper, CTC paper). Be able to explain
   hidden state, vanishing gradients, why GRU/LSTM, bidirectionality, and how CTC handles alignment.
2. Sanity check: **overfit ~50 clips** locally until WER ≈ 0. If it can't, something is broken.
3. Smoke-test on Modal: `modal run modal_app/train.py --run-name smoke --epochs 1` on the subset.
4. Full training run on the whole dataset (`--detach`). Track loss and dev WER per epoch.
5. Experiments, one change at a time, each logged in `docs/experiments.md`:
   GRU vs LSTM, depth / width, SpecAugment, and unidirectional (streaming) vs bidirectional.
6. Add **beam search + a language model** (KenLM on clinical text) in `decode.py` and measure the gain.
7. Produce `best.pt` and a short model card: architecture, parameters, training time, cost.

**Done when:** a checkpoint in `/vol/checkpoints/<run>/best.pt` beats the previous run on dev,
with the experiment log filled in.

**Hands off to:** Interface Lead (checkpoint for serving), Evaluation Lead (checkpoint for test eval).

### 3. Baseline & Evaluation Lead

**Goal:** make the comparison honest and the findings clear for Ayamra.

**Steps**
1. Own `metrics.py`: WER, CER, per-group WER (`wer_by`), and medical-term recall. Grow
   `configs/medical_terms.txt` from the clinical transcripts.
2. Build `baselines/whisper/`: fine-tune Whisper-small on the same features or splits (Modal A100).
   Also report zero-shot Whisper so we know what fine-tuning bought us.
3. Write `eval.py`: run any checkpoint on the **test** split and write a report to `/vol/eval/<run>/`
   (overall, clinical vs general, by country, accent and gender, term recall, latency).
4. Error analysis: the 50 worst utterances. Which accents? Which words? Drug names? Numbers?
5. Keep the cost sheet: GPU hours × price for every run.
6. Lead the **report and presentation**: RNN vs Whisper results table, the plain-language explainer,
   licence and privacy risks, and a recommendation.

**Done when:** both models have test-set reports on identical normalisation, and the report draft is
circulated a few days before submission.

**Hands off to:** everyone (numbers for the report), Interface Lead (numbers for the demo's compare view).

### 4. Interface & Deployment Lead

**Goal:** a dictation app a doctor could actually use, backed by our model on Modal, plus the
shared Modal setup.

**Steps**
1. Set up shared infra: Modal workspace, Volume `ayamra-asr-data`, `modal_app/common.py`.
   Make sure all four members can run `modal run` against it.
2. Design the UX first (Figma or paper): Dictate → Review & edit → Sign, with note sections.
   Get a quick check from the team (and a clinician if anyone knows one).
3. Build `web/` against a **mock API** right away, so UI work doesn't wait on training.
   See `web/README.md` for screens and the API contract.
4. Bring up `modal_app/serve.py` (`modal serve`) as soon as there is any checkpoint, even a bad one.
   Wire the UI to it.
5. Add the **compare view** (RNN vs Whisper on the same audio, with latency) for the presentation.
6. Measure real latency and cold-start time, deploy with `modal deploy`, and lock CORS to the UI's URL.
7. Write the deployment section of the report: architecture diagram, serving cost, and what production
   would need (data residency, auth, audit log, EHR integration).

**Done when:** the deployed UI records, transcribes with our model, lets the doctor edit and sign,
and is demo-ready on a phone.

**Hands off to:** the whole team for the final presentation.

---

## Timeline

| Week | Data | Modeling | Baseline & Eval | Interface |
|---|---|---|---|---|
| 1 | HF access, exploration, subset features | Read up, overfit test locally | Metrics, term list, zero-shot Whisper | Modal setup, UX design, UI on mock |
| 2 | Full feature extraction, data card | Full training run, first experiments | Whisper fine-tune, `eval.py` | Serve first checkpoint, wire UI |
| 3 | Fix data issues found in eval | Experiments, beam + LM | Test reports, error analysis | Compare view, deploy, latency |
| 4 | Report section | Report section, final model | Report + slides lead | Demo polish, report section |

## Repo layout

```
src/ayamra_asr/
  data/text.py        normalisation + character vocab (shared contract)
  data/features.py    audio -> log-mel (shared contract)
  data/dataset.py     feature dataset + CTC collate
  models/rnn_ctc.py   conv + BiGRU + CTC head
  train.py            training loop
  decode.py           greedy CTC decoding (beam search TODO)
  metrics.py          WER, CER, per-group WER, medical-term recall
modal_app/
  common.py           Modal app, image, Volume
  prepare_data.py     HF -> features on the Volume
  train.py            GPU training job
  serve.py            FastAPI transcription endpoint
configs/              model configs, medical terms
web/                  dictation UI
docs/                 experiment log, data card, report material
tests/                fast CPU tests
```

## Getting started

```bash
git clone https://github.com/ASU-MICS-2028/nlp-group-3-prosit-3 && cd nlp-group-3-prosit-3
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
pytest                      # should pass on CPU in seconds

pip install modal && modal setup
modal secret create huggingface HF_TOKEN=hf_xxx
modal run modal_app/prepare_data.py --subset ghana --limit 200   # tiny end-to-end check
```

See `CONTRIBUTING.md` for branches, PRs and the rules about shared files.
