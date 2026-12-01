"""Data package: text normalisation + vocabulary, log-mel features, and the training dataset.

Owner: Data & Features Lead.

- text.py      the character vocabulary, normalize(), encode(), decode_ids()   (shared contract)
- features.py  log_mel(): audio -> (frames, 80) log-mel features              (shared contract)
- dataset.py   FeatureDataset + collate(): read the prepared features for training

Changing text.py or features.py invalidates trained checkpoints: tell the group first.
"""
