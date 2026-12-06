# Plain-code rewrite: what changed and how it was checked

**Goal:** rewrite Python shortcuts as plain, step-by-step code, so each of us can explain
our own lines in the viva without AI. **What the code computes did not change.**

## What changed

| File | Whose code | What was rewritten |
|---|---|---|
| `src/ayamra_asr/eval.py` | Eugene | Two-loop comprehension (`GRID`), filtered comprehension (medical terms), nested comprehension (group columns), 4 dictionary merges (now built key by key), the chained "if … else if … else" (decoding description), 4 `a, b = x, y` |
| `src/ayamra_asr/metrics.py` | Eugene | `hit += t in h` (adding True/False) is now `if t in h: hit += 1`; dictionary comprehension in `wer_by` is a loop; `r, h = …` and `hit = total = 0` are split; the final conditional is if/else |
| `src/ayamra_asr/decode.py` | Eugene | `ids, prev = [], None` split; the nested comprehension that turns beam-search tokens into text is a loop, one step per line |
| `src/ayamra_asr/data/text.py` | Henry K | Filtered generators in `normalize()`, `_verbalise_number`, `encode()` and `decode_ids()` are loops; inline conditionals in `number_to_words` and `_expand_unit` are if/else; the dotted-abbreviation `lambda` is now `_remove_dots()`; comments explain `divmod` and `split` |
| `src/ayamra_asr/data/dataset.py` | Henry K | Reading `manifest.jsonl` (skipping blank lines) is a loop |
| `notebooks/01_explore.ipynb` | Henry K | Abbreviation-scan cell: the two-loop comprehension that joins rows is two plain loops |
| `src/ayamra_asr/data/prepare.py` | Eugene | The `lambda: None` default is now a named function `_do_nothing`; the filtered generator listing per-shard manifests is a loop |
| `src/ayamra_asr/serve.py` | Eugene | Model loading is one step per line |
| `src/ayamra_asr/train.py` | Eugene, Henry O | In `config_changes` (Henry O): `old, new = …` split, two inline conditionals are if/else. In `train()`/`evaluate()`: model creation is one step per line, `start, best, history = …` and `refs, hyps = …` are split |
| `tests/test_pipeline.py` | Eugene, Henry O | Splits of `data, out = …` and `real_eval, calls = …`; `flaky_eval(*a)` now names its three arguments |

Each file is its own commit, so any part can be undone on its own.

## What was left alone, and why

- **Sort keys and `defaultdict(lambda: …)`** (8 places). These are one-line and allowed by the rules.
- **`RNNCTC(len(VOCAB), **model_settings)` and `spec_augment(feats, **augment)`** (5 places). The
  `**` hands each config setting to the function as a named argument. An exact replacement would
  have to copy the function's own checks: unknown settings raise an error, and missing ones use
  defaults. So the value now has a name and a comment explains the `**`.
- **`gh_seconds += row["duration"] or 0`** in Henry K's notebook. The checker flagged it, but it
  adds a number (the duration, or 0 if missing), not True/False.
- **The security checks in `serve.py`** (upload size, undecodable audio, too-short audio). Not
  touched.
- **Liza's files** (`baselines/whisper/zero_shot.ipynb`, `baselines/whisper/analyse_errors.py`).
  Not touched, because she was working in them. They still contain 7 filtered or nested
  comprehensions, 4 `a, b = x, y`, 2 cases of adding True/False and 1 dictionary merge. Liza can
  rewrite them the same way if she wants to.

## How it was checked

For every file, the **old** code (from git) and the **new** code were run on the same inputs, and
every result was compared: return values, saved files and the errors raised. Two problems with
the checking itself were caught and fixed along the way:
- `NaN` never equals itself, so results are compared as JSON text.
- Random temporary folder names made identical runs look different, so fixed folders are used.

| Code | Inputs | Results compared | Outcome |
|---|---|---|---|
| `eval.py` | Random rows (missing, `None` and empty values, duplicate ids), empty input, zero audio hours, blank references, a `None` hypothesis, a missing key. `main()` run end to end on a tiny CPU model for the greedy, beam, LM and tune branches. | 133 | Identical (2 identical errors) |
| `metrics.py` + `decode.py` | 60 random cases (units, decimals, accents, punctuation, empty strings, unequal list lengths, duplicate and empty terms); greedy decoding on 40 random batches (length 0, and longer than the sequence); beam text assembly on 30 fake decoder outputs | 612 | Identical (87 identical errors from jiwer) |
| `text.py` + `dataset.py` | 400 random strings (units, dotted abbreviations such as B.P. and p.m., decimals, thousands separators, accents, curly quotes, non-Latin scripts, huge numbers, empty text); `number_to_words` from 0 to 2⁴⁰; out-of-range ids; manifests with blank lines, bad JSON, string durations and duplicates, for 5 values of `max_seconds` | 1,023 | Identical (9 identical errors) |
| `train.py` + `serve.py` | Tiny deterministic CPU training: plain, with SpecAugment, from another run's weights, resumed, and two refused resumes; 40 random `config_changes` cases; the real API on WAVs of 0.05–2.3 s, garbage, empty and oversized uploads | 55 | Identical (2 identical errors) |
| `prepare.py` | The real `python -m ayamra_asr.data.prepare` script, 5 settings, against a fake `datasets` module | 97 files | Identical |
| Notebook cell | The old and new block, cut from the notebook files, on 50 random sets of fake files | 50 | Identical |
| **Real data** | All 6,318 real test predictions of bigru-v2, scored before and after the rewrite | WER, CER, term recall, per group | Identical |

After rebasing onto Henry K's latest `normalize()` (dotted abbreviations), every check was run
again against that version: all identical. `pytest`: 13 passed. No file in the repo is written by
a script, so there were no saved results to re-generate.

**Not re-run:** GPU training on the full data, the Colab evaluation jobs, the flashlight beam
search (not installable here) and the Hugging Face downloads. For those, the changed blocks were
compared on fake inputs instead.

## How AI was used

Eugene asked Claude (Anthropic's model, through Claude Code) to do this rewrite and approved the
plan. Claude:
- wrote the `ast`-based script that counted the shortcuts;
- made every code change;
- wrote and ran the old-versus-new comparison scripts and reported their results;
- wrote the commit messages and this note.

The comparison scripts are not in the repo; ask Eugene if you want to re-run them.

## Each person: re-read these, then say how you checked

**Henry K:** in `data/text.py`: `number_to_words`, `_verbalise_number`, `_expand_unit`,
`_remove_dots`, `normalize`, `encode`, `decode_ids`. Also `FeatureDataset.__init__` in
`data/dataset.py`, and the abbreviation-scan cell in `notebooks/01_explore.ipynb`.
> How I checked it (Henry K, in your own words):

**Henry O:** `config_changes` in `train.py`, and `test_resume_refuses_a_different_config` in
`tests/test_pipeline.py`.
> How I checked it (Henry O, in your own words):

**Eugene:**
- `eval.py`: `load_model`, `run_model`, `build_report`, `write_outputs`, `main`, `GRID`.
- `metrics.py`: `wer_by`, `term_recall`.
- `decode.py`: `greedy_decode`, `BeamDecoder.__call__`.
- `data/prepare.py`: `prepare_split` and the manifest merge at the end.
- `serve.py`: `get_model`.
- `train.py`: `train`, `evaluate`.
- `tests/test_pipeline.py`: `test_train_resumes_from_last`, `test_serve_transcribe`.

> How I checked it (Eugene, in your own words):

**Liza:** nothing changed in your files.
