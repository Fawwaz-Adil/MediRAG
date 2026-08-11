# Study Results

Outputs of the chunking study. See [../README.md](../README.md) for full methodology and discussion.

- `benchmark_results.json` — Recall@1/3/5 for each of the five chunking configurations, plus per-question hit/miss detail, computed over the 38 answerable questions.
- `recall_comparison.png` — Recall@1/3/5 plotted across the five configurations.

To regenerate, run `python build_index.py`, `python run_eval.py`, then `python analyze.py` from the `study/` directory.
