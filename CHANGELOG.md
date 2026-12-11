# Changelog

## 1.0.0 (2026-12-12)

First proper release.

- `roman-sentiment` command with `predict`, `batch`, `eval`, `train` and `serve`
- Python API: `predict()`, `analyze()`, `SentimentModel`
- spelling normalization for common Roman Urdu variants
- negation handling (`acha nahi` -> `NOT_acha`) and "lekin/magar" handling
- positive/negative word lists as extra features
- 305 labeled sentences bundled, 89.8% accuracy with 5-fold cross validation
- web page and JSON API using only the standard library
- train and save your own model from any labeled CSV
