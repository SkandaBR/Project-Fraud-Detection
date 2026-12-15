LightGBM artifacts (< 15 MB, approach.md). Regenerate with `uv run python -m src.scoring.train`.
`model_meta.json` records metrics and the quality gate; a `below_baseline` model may route to REVIEW but never BLOCK.
