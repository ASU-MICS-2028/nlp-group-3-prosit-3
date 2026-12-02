# Experiment log

One row per training run. Fill it in the same day you run it.

| Date | Run name | Owner | Model / config | Data | Epochs | Dev WER | Test WER | Notes |
|---|---|---|---|---|---|---|---|---|
| 2026-12-01 | smoke | Eugene | rnn_base.yaml, 3 epochs | tiny (200 clips/split) | 3 | 1.00 | | Colab T4, pipeline check only; loss 5.9 → 3.2 |
| 2026-12-02 | bigru-v1 | Eugene (for RNN lead) | rnn_base.yaml | full (172.9 h train) | 30 (running) | 0.945 @ ep 2 | | Colab A100, ~6 min/epoch; max_seconds 20 drops 5,092 train clips; CER 0.44 @ ep 2 |
