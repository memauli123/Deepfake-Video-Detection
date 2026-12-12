# Evaluation

The current spatial and full-fusion trainers compute video-level validation and test metrics and write run outputs to the requested external output directory. The repository does not currently contain an independent evaluation package implementation or the saved metrics/prediction artifacts from the reported Kaggle runs.

Threshold selection must use validation predictions only. Freeze the selected threshold and model before evaluating the held-out test split. Do not use test outcomes to tune either.
