# Experiment log

One row per training run. Fill it in the same day you run it.

| Date | Run name | Owner | Model / config | Data | Epochs | Dev WER | Test WER | Notes |
|---|---|---|---|---|---|---|---|---|
| 2026-12-01 | smoke | Eugene | rnn_base.yaml, 3 epochs | tiny (200 clips/split) | 3 | 1.00 | | Colab T4, pipeline check only; loss 5.9 → 3.2 |
| 2026-12-02 | bigru-v1 | Eugene (for RNN lead) | rnn_base.yaml (BiGRU 4×512, batch 32, lr 5e-4) | full (172.9 h train) | 30 | **0.603** (best @ ep 29) | | Colab A100, 2 h 48 min, ~23 units. Overfits: train loss ~0.1 while dev WER flat at ~0.60 from ep 21 → try SpecAugment / more dropout. max_seconds 20 drops 5,092 train clips. Greedy decoding, no LM. CPU inference ~100 ms per 5 s clip. |
