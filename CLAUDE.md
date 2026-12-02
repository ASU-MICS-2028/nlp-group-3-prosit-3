# CLAUDE.md: ICS554 Prosit 3 (Ayamra Clinical Dictation), Group 3

Read this first. It tells an AI assistant who I am, how to help me, and where this project stands.

## Who I am and how to help me

- I'm Henry Kofi Brandoh, MPhil student in Intelligent Computing Systems at Ashesi University. Call me "Sir".
- I'm the **Data & Features Lead** for this project.
- Teach from **first principles**: explain *why* before each step.
- Keep explanations **short and simple**. If I need more, I'll ask.
- **Define every technical term in brackets** the first time you use it.
- Go **one small step at a time** and wait for me to confirm before moving on.
- No analogies unless I ask. Be direct.
- I must be able to explain every line I submit: the **viva quiz is 35%** of the grade.

## The task (from the Prosit 3 brief)

Ayamra, a network of African hospitals, wants doctors to dictate clinical notes and have them transcribed.
A consultant suggested an **RNN** trained on **AfriSpeech-200**. We must answer:
1. What are RNNs, and how can they solve this?
2. Are RNNs the best approach? Pros and cons versus other approaches.
3. Would we recommend RNNs? If not, what instead, and why?
4. Build a speech-to-text system that solves the problem.

Deliverables: code on GitHub, an **ACL-style technical report (under 10 pages)**, and a **10-minute team presentation**.
The **GitHub link must be on the first page** of both the report and the slides.
**Submission: Sunday 6 December 2026.**

## Team roles

| Role | Owner |
|---|---|
| Data & Features Lead | **Henry Kofi Brandoh (me)** |
| RNN Modeling Lead | Henry Olletey |
| Baseline & Evaluation Lead | Liza Aikins |
| Interface & Deployment Lead | Eugene Sewor |

## Dataset

- We use **`evie-8/afrispeech-200`**, approved by our lecturer. It's an open Parquet copy of AfriSpeech-200 (~67k clips).
  - Splits: `train` (57.8k), `dev` (3.23k), `test` (6.32k).
  - Columns: `audio`, `transcript`, `accent`, `country`, `domain` (clinical / general), `gender`, `age_group`, `duration`, `speaker_id`.
- The official `intronhealth/afrispeech-200` is gated (my access request is pending), so we don't use it.
- In the report, still **cite the original paper**: Olatunji et al. (2023), *AfriSpeech-200*, TACL.
- Licence: **CC BY-NC-SA 4.0** (non-commercial only).
- The full dataset is about **63.6 GB**. Never download it to my laptop.
- Because of the deadline, we work on a **Ghana subset** (`country` = GH / Ghana), not the full dataset.

## My workflow

1. **Write code in VS Code** on my Mac (repo cloned locally).
2. **Push to GitHub, straight to `main`**. The team agreed to no PR reviews:
   `git pull` → `git add .` → `git commit -m "..."` → `git pull` → `git push`
3. **Run on Kaggle** (cloud notebooks with a free GPU):
   ```python
   !git clone https://github.com/ASU-MICS-2028/nlp-group-3-prosit-3.git   # first time only
   %cd nlp-group-3-prosit-3
   !git pull                      # every time the code changes
   !pip install -q -e .           # makes the src/ayamra_asr package importable
   ```
   - Kaggle can't see files on my PC; code reaches it only through GitHub.
   - Turn on **Settings → Internet → On**.
   - Stay on CPU while exploring, and switch to **GPU T4 x2** only for training (weekly GPU quota).
- The team also has a **Modal** setup in `modal_app/` (cloud GPUs) for the full pipeline.

## Repo map

Repo: https://github.com/ASU-MICS-2028/nlp-group-3-prosit-3

```
src/ayamra_asr/
  data/            ← MY AREA
    text.py        VOCAB, normalize(), encode(), decode_ids()   (shared contract)
    features.py    log_mel(): audio -> (frames, 80) log-mel     (shared contract)
    dataset.py     FeatureDataset + collate() for training
  models/rnn_ctc.py   BiGRU + CTC model (Modeling Lead)
  train.py, decode.py, metrics.py
modal_app/
  prepare_data.py  ← MY AREA: download, filter (--subset all|ghana), compute features
  common.py, train.py, serve.py
notebooks/01_explore.ipynb   ← MY NEXT TASK
configs/rnn_base.yaml, configs/medical_terms.txt
docs/experiments.md          log every training run here
tests/test_pipeline.py       run `pytest` before pushing
```

**Shared contracts:** changing `text.py` or `features.py` breaks trained models and changes every WER score, so tell the group first.

## What's done

- [x] Fixed the `.gitignore` bug: `data/` was hiding `src/ayamra_asr/data/`, and is now `/data/` (PR #1, merged).
- [x] Switched `prepare_data.py` to `evie-8/afrispeech-200`, with the split `validation` renamed to `dev` and a new `--subset ghana` option (PR #1).
- [x] Created the missing `src/ayamra_asr/data/` package (`text.py`, `features.py`, `dataset.py`). `pytest`: 4 passed (PR #2, merged).

## My next steps (Data Lead)

1. **Explore the data** in `notebooks/01_explore.ipynb` (run on Kaggle): clips per country / accent / domain, duration histogram, transcript quirks. Confirm the exact value used for Ghana in `country`.
2. **Build the Ghana subset** and hand it to the Modeling Lead.
3. **Improve `normalize()`**: units ("15mg" → "fifteen milligrams") and common clinical abbreviations, with a test for each rule.
4. **Write the data card** (`docs/data_card.md`): source, splits, demographics, imbalance, licence, known issues.
5. Write **my section of the report** on the data.

## Key concepts to be able to explain (viva)

- **RNN** (a network that reads a sequence one step at a time, keeping a memory called the hidden state), **GRU/LSTM** (RNN types that remember longer), **bidirectional** (reads forwards and backwards).
- **CTC** (Connectionist Temporal Classification: lets the model learn without knowing which audio frame matches which letter; uses a "blank" symbol).
- **Log-mel features** (audio cut into 25 ms windows every 10 ms, so ~100 frames per second; energy in 80 frequency bands on the mel scale; then the log).
- **WER** (word error rate: the share of words wrong) and **CER** (the same for characters).
- **Why Transformers / Whisper usually beat RNNs** for ASR today: attention, large-scale pretraining, and parallel training.
