# Chunking Study

A small empirical study on how chunking strategy affects retrieval quality in the MediRAG corpus. It sweeps five chunking configurations over a hand-labeled evaluation set and measures retrieval recall. This is a first study on a narrow corpus; read the numbers as suggestive, not conclusive. See the [Limitations](#limitations) before drawing any general conclusion.

## Research question

The production app chunks each source PDF at 500 words with 50 words of overlap. That value was chosen by default, not by measurement. The question here is narrow and practical: for this specific corpus and embedding model, does chunk size and overlap meaningfully change how often the passage containing the answer is actually retrieved, and is the 500/50 default a reasonable choice compared to the alternatives? The study measures retrieval only — whether the right passage reaches the top of the ranked list — not the quality of the final generated answer.

## Dataset

The evaluation set is `eval_set.jsonl`: 40 questions I wrote and labeled by hand, 20 over the children's-health PDF and 20 over the adult-wellbeing PDF. Each line is one question with these fields:

- `id`, `category` (`children` or `adult`), `question`
- `ground_truth_section` — the heading of the source section that answers the question
- `ground_truth_text` — a passage copied verbatim from the PDF that contains the answer
- `expected_answer` — a short reference answer written in my own words
- `question_type` — one of the categories below

The two source PDFs (`children_health.pdf`, `adult_wellbeing.pdf`) are medical reference guides that were AI-generated with ChatGPT for this project and exported to PDF; they are a controlled, synthetic test corpus, not authoritative clinical sources. Ground truth was labeled by reading the two source PDFs directly and copying the exact passage that answers each question into `ground_truth_text`, together with the section heading it came from. Questions that the corpus does not answer were labeled `not_answerable`, with `ground_truth_section` set to `NOT_IN_CORPUS` and an empty `ground_truth_text`.

Question-type breakdown (40 total):

| question_type | count | what it tests |
|---|---|---|
| list_retrieval | 18 | retrieving a set of items (symptoms, risk factors, vaccine schedules) |
| fact_lookup | 13 | a single specific fact (a threshold, dose, definition) |
| multi_section | 4 | an answer that spans two labeled subsections (e.g. risk factors *and* symptoms) |
| edge_case | 3 | safety-sensitive or indirectly phrased questions |
| not_answerable | 2 | deliberately out-of-corpus; the expected behavior is to say the text does not cover it |

The two `not_answerable` questions are excluded from the recall calculation, so recall is computed over the 38 answerable questions.

## Configurations tested

From `configs.py`. Sizes and overlaps are in **words** (the extracted text is split on whitespace, not tokenized).

| name | chunk size (words) | overlap (words) |
|---|---|---|
| small_no_overlap | 150 | 0 |
| medium_overlap | 300 | 30 |
| baseline_current | 500 | 50 |
| medium_high_overlap | 500 | 150 |
| large_overlap | 800 | 100 |

`baseline_current` matches the production app's chunking. The sweep varies size at low overlap (150 → 300 → 500 → 800) and, at a fixed size of 500, varies overlap (50 vs 150).

## Methodology

**Indexing (`build_index.py`).** For each configuration and each category PDF, the full text is extracted with PyMuPDF, concatenated across pages, and split into words. A sliding window of `chunk_size` words advances by `chunk_size − overlap` words per step, and empty chunks are dropped. Each chunk is embedded with `sentence-transformers` (`all-MiniLM-L6-v2`), and the vectors are stored in a FAISS `IndexFlatL2` (exact L2-distance search). The chunk texts are pickled alongside each index. Outputs land in `vector_stores/<config_name>/{children,adult}.index` and the matching `_chunks.pkl`.

**Evaluation (`run_eval.py`).** For each configuration, both indexes and their chunk lists are loaded. Every answerable question is embedded with the same model, and the top 5 chunks are retrieved from the index for that question's category. A question counts as a **hit at K** if any of the top-K retrieved chunks contains the first 30 characters of the question's `ground_truth_text`, with both sides lowercased — a prefix substring test, not a semantic comparison. Recall@K is the number of hits at K divided by 38 (the answerable questions). Per-config summaries and per-question hit/miss detail are written to `results/benchmark_results.json`.

**Analysis (`analyze.py`).** Reads the results JSON, prints a summary table, and plots Recall@1/3/5 across the five configurations to `results/recall_comparison.png`.

## Results

Recall over the 38 answerable questions. Raw hit counts (out of 38) are shown alongside the percentages, since the sample is small.

| Configuration | size / overlap | Recall@1 | Recall@3 | Recall@5 |
|---|---|---|---|---|
| small_no_overlap | 150 / 0 | 18.42% (7/38) | 26.32% (10/38) | 26.32% (10/38) |
| **medium_overlap** | **300 / 30** | **23.68% (9/38)** | **28.95% (11/38)** | **28.95% (11/38)** |
| baseline_current | 500 / 50 | 13.16% (5/38) | 21.05% (8/38) | 28.95% (11/38) |
| medium_high_overlap | 500 / 150 | 21.05% (8/38) | 26.32% (10/38) | 28.95% (11/38) |
| large_overlap | 800 / 100 | 15.79% (6/38) | 26.32% (10/38) | 28.95% (11/38) |

![Recall comparison](results/recall_comparison.png)

## Discussion

The clearest pattern is at the top of the ranked list. `medium_overlap` (300/30) had the highest Recall@1 at 9/38, while the production default `baseline_current` (500/50) had the lowest at 5/38. The three configurations with smaller or medium chunks (150, 300, and 500/150) all placed the correct passage first more often than the two configurations with the largest effective chunks. A plausible reading is that smaller chunks are tighter semantic units, so a single chunk's embedding is less diluted and ranks higher for a focused question — but this is an interpretation of a few questions on a small set, not a demonstrated mechanism.

The second pattern is a ceiling. Four of the five configurations converge to 11/38 (28.95%) at Recall@5, and the fifth is only one question below. In other words, by the time five chunks are retrieved, the configurations recover almost the same set of answers; they differ mainly in *ranking*, i.e. how high the correct chunk sits, not in *whether* it is found at all. Chunking choice moved Recall@1 by about ten points but left the Recall@5 ceiling roughly flat.

That ceiling is the more important finding for this corpus. Regardless of chunking, roughly 70% of answerable questions never surface the labeled passage within the top five results. This suggests the binding constraint is not chunk geometry but something upstream of it — the embedding model, the dense-only retrieval method, or the strictness of the grader — and that further chunking tuning is likely to yield little. The natural next experiments are hybrid retrieval (BM25 + dense) or a cross-encoder reranker, and a grader that credits semantic matches.

What the numbers do not support: any claim of statistical significance, any ranking of configurations beyond "smaller/medium chunks ranked answers higher here", or any conclusion about answer quality, since generation is not evaluated.

## Limitations

- **Sample size.** 40 questions, 38 scored. Recall moves by about 2.6 points per question, so the gaps between configurations are within the range that a handful of relabeled or reworded questions could erase. No significance testing was done, and none would be meaningful at this n.
- **Narrow, synthetic corpus.** Two PDFs (AI-generated medical reference guides, not authoritative sources), one domain, one embedding model (`all-MiniLM-L6-v2`), one distance metric (L2), one retrieval depth (top 5). Results describe this setup only and should not be assumed to transfer to other corpora, models, or retrievers.
- **Grading is coarse.** The hit test is a substring match on the first 30 characters of the ground-truth passage. It cannot credit a correct but paraphrased retrieval, so it likely understates true retrieval quality; and because it keys on a short prefix, it could in principle over-credit if that prefix is generic. It adds noise to the comparison in both directions.
- **Abstention is not measured.** The two `not_answerable` questions are excluded from recall, so the study says nothing about whether the system correctly declines to answer out-of-corpus questions.
- **Word-based chunking.** Chunk sizes are counts of whitespace-separated words, not model tokens, so they do not map directly onto the embedding model's token window.
- **Retrieval only.** The study evaluates retrieval, not the end-to-end pipeline. Answer correctness, faithfulness to the retrieved context, and the LLM step are all out of scope.
- **Reproducibility drift.** Retrieval is deterministic for a fixed set of library and model versions, but different versions of the embedding model or FAISS could shift the exact numbers on a re-run.

## Reproducing the results

The scripts use paths relative to this `study/` directory, so run them **from inside `study/`**:

```bash
cd study
python build_index.py    # builds vector_stores/<config>/ for all five configurations
python run_eval.py       # writes results/benchmark_results.json
python analyze.py        # writes results/recall_comparison.png
```

Notes:

- `build_index.py` resolves the corpus from `../pdfs` relative to the script, so no path editing is needed; just ensure the two source PDFs are present in `pdfs/`.
- `vector_stores/` is regenerated by `build_index.py` and is not committed. The committed `results/benchmark_results.json` and `results/recall_comparison.png` are the outputs of the run reported above; re-running the scripts overwrites them.
