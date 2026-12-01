# How we work

- **Branches**: `data/<topic>`, `model/<topic>`, `eval/<topic>`, `ui/<topic>`. Never push straight to `main`.
- **PRs**: small, one topic each, at least one teammate reviews. Run `pytest` first.
- **Never commit** audio, features or checkpoints. They live in the Modal Volume `ayamra-asr-data`.
- **Shared contracts**: `src/ayamra_asr/data/text.py` (vocab + normalisation) and
  `src/ayamra_asr/data/features.py` (log-mel) are used by training, evaluation and serving.
  Changing either needs a heads-up in the group chat, because it invalidates trained checkpoints.
- **Experiments**: every training run gets a row in `docs/experiments.md`.
- **Modal costs**: smoke-test on the small subset first, use `--detach` for long runs, and stop
  anything you forgot (`modal app list`, `modal app stop`).
