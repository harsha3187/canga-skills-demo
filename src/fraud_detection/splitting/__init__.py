"""Freeze the chronological train, validation and test split of the Kaggle file (#20).

`python -m fraud_detection.splitting` writes the split (standard library only). The training and
evaluation jobs read it through `fraud_detection.splitting.partitions`, and the replay check after
the final evaluation samples it through `fraud_detection.splitting.replay`.
"""
