# Replay the F1 benchmark pipeline for the F3 transfer evaluation

Evaluate all five S4D quantile checkpoints in each of the five training folds
on the two F3 lives in the original temporal holdout. Use the benchmark's
shared F1-only holdout preprocessing rather than switching to fold-local
preprocessing: this keeps the evaluation protocol fixed when changing fault
mode. Replay the original five F1 holdout lives against saved predictions
before scoring F3; stop and investigate if replay fails, with no silent
fallback to a different transformer.

Keep quantitative results from all five folds, but use one fold for both figure
families. Select it from the original F1 validation records by the lowest mean
checkpoint validation loss across the five quantiles (lower fold number breaks
ties). If the historical ranking cannot be tied to the checkpoints, use fold 1,
as in the saved F1 figures, and label it as a fallback rather than a validation
winner. Never use F3 results to choose the fold.
