# How we work

- **Branches**: `data/<topic>`, `model/<topic>`, `eval/<topic>`, `ui/<topic>`. Never push straight to `main`.
- **PRs**: small, one topic each, at least one teammate reviews. Run `pytest` first.
- **Never commit** audio, features or checkpoints. They live on the team Drive (`ayamra/`, see `docs/colab.md`).
- **Shared contracts**: `src/ayamra_asr/data/text.py` (vocab + normalisation) and
  `src/ayamra_asr/data/features.py` (log-mel) are used by training, evaluation and serving.
  Changing either needs a heads-up in the group chat, because it invalidates trained checkpoints.
- **Experiments**: every training run gets a row in `docs/experiments.md`.
- **Colab costs**: smoke-test on a small subset first, keep outputs on Drive, and stop the runtime
  when you're done; it bills by the hour even when idle.
