# Experiment log

One row per training run. Fill it in the same day you run it.

| Date | Run name | Owner | Model / config | Data | Epochs | Dev WER | Test WER | Notes |
|---|---|---|---|---|---|---|---|---|
| 2026-12-01 | smoke | Eugene | rnn_base.yaml, 3 epochs | tiny (200 clips/split) | 3 | 1.00 | | Colab T4, pipeline check only; loss 5.9 → 3.2 |
| 2026-12-02 | bigru-v1 | Eugene (for RNN lead) | rnn_base.yaml (BiGRU 4×512, batch 32, lr 5e-4) | full (172.9 h train) | 30 | **0.603** (best @ ep 29) | | Colab A100, 2 h 48 min, ~23 units. Overfits: train loss ~0.1 while dev WER flat at ~0.60 from ep 21 → try SpecAugment / more dropout. max_seconds 20 drops 5,092 train clips. Greedy decoding, no LM. CPU inference ~100 ms per 5 s clip. |
| 2026-12-06 | bigru-v1 (test) | Eugene | eval.py, greedy / beam 64 (no LM) | full test (6,318 clips, 18.6 h) | | 0.602 dev | **0.564** | Test WER greedy 0.564 / beam 0.564; CER 0.232; clinical 0.523 vs general 0.610; medical-term recall 0.29; CPU latency ~150 ms. Reports in `ayamra/eval/bigru-v1-*`. |
| 2026-12-06 | bigru-v2 | Eugene | rnn_specaug.yaml: init from bigru-v1, SpecAugment (2×F27, 2×T50), dropout 0.3, lr 3e-4 | full | 8 | **0.599** (ep 8) | **0.564** (beam) | Colab L4, ~1 h, ~3 units. Dev WER 0.637 → 0.599. Test CER 0.227, term recall 0.33, CPU latency ~106 ms. Small gain only. 4-gram KenLM built (`ayamra/eval/lm4_train.arpa`; 11 % of test sentences appear in train text), but LM decoding blocked: kenlm/flashlight bindings won't install on Colab's Python 3.13. |
| 2026-12-06 | whisper-small-zeroshot-test-n200 | Liza | openai/whisper-small, zero-shot, greedy, language=en (`baselines/whisper/zero_shot.ipynb`) | first 200 test clips only (0.45 h; Igbo, Setswana, siSwati, not representative) | – | | 0.286 | Quick check only, not the final number. Colab T4. CER 0.166; clinical 0.312 vs general 0.269; RTF 0.044; batch-1 GPU latency 556 ms median. 82/200 hypotheses contain spoken punctuation ("full stop", "slash"); stripping it gives WER 0.227. Results in `baselines/whisper/results/whisper-small-zeroshot-test-n200/`. |
