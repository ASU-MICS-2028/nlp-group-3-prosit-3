# bigru-v1 training record

Raw output of the first BiGRU-CTC training run (30 epochs, A100, 2 h 48 min), copied from its
checkpoint folder so the numbers in the report can be traced. The checkpoint itself is not committed.

- `train.log`: training loss during each epoch and dev WER after each epoch.
- `history.json`: dev WER per epoch as JSON (epochs counted from 0).

Dev WER fell from 0.99 after epoch 1 to 0.603 at epoch 30 (report, Table 2).
