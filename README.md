# MediRAG

MediRAG: a medical-reference RAG chatbot, plus an empirical study on how chunking strategy affects retrieval quality.

The chatbot answers questions from a small set of medical reference guides using retrieval-augmented generation. The `study/` folder contains a self-contained experiment that sweeps five chunking configurations over a hand-labeled evaluation set and measures retrieval recall.

## Demo

MediRAG is a Streamlit app with two tabs — children's health and adult wellbeing — each backed by its own FAISS index built from a source PDF. A question is embedded, the nearest chunks are retrieved, and the retrieved context is passed to a Groq-hosted Llama 3.1 8B model, which is instructed to answer only from that context. The retrieved source chunks are shown alongside each answer.

<!-- To add a screenshot: save it as docs/screenshot.png and uncomment the next line. -->
<!-- ![MediRAG app](docs/screenshot.png) -->

### Running it

Requires Python 3.11+ (developed on 3.14) and a Groq API key.

```bash
# 1. Create and activate a virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS / Linux

# 2. Install dependencies
pip install -r requirements.txt

# 3. Provide your Groq API key: copy .env.example to .env and set GROQ_API_KEY
#    (get a free key at https://console.groq.com/keys)

# 4. Build the vector store from the PDFs (not committed; must be generated)
python ingest.py

# 5. Launch the app
streamlit run app.py
```

## Corpus

The corpus is two medical reference guides in `pdfs/`: one on children's health, one on adult wellbeing. **These guides were AI-generated (with ChatGPT) for this project and exported to PDF** — they serve as a small, self-contained test corpus for the retrieval experiment. They are not sourced from clinical literature and are not authoritative medical content.

This is an educational project about retrieval-augmented generation and retrieval evaluation. It is not a medical device, and nothing in it is medical advice.

## Tech stack

| Component | Library | Version |
|---|---|---|
| Language | Python | 3.11+ (developed on 3.14) |
| Web UI | Streamlit | 1.35.0 |
| PDF text extraction | PyMuPDF (`fitz`) | 1.24.5 |
| Embeddings | sentence-transformers (`all-MiniLM-L6-v2`) | 2.7.0 |
| Vector index | faiss-cpu (`IndexFlatL2`) | 1.8.0 |
| LLM | Groq (Llama 3.1 8B, `llama-3.1-8b-instant`) | groq 0.9.0 |
| Env config | python-dotenv | 1.0.1 |

The study's `analyze.py` additionally uses `matplotlib` and `pandas`, and `numpy` is used throughout; all three are pinned in `requirements.txt`.

## Repository structure

```
medical_rag_chatbot/
├── app.py                # Streamlit chat UI (two tabs: children / adult)
├── ingest.py             # Builds the production FAISS vector store from pdfs/
├── rag_engine.py         # Retrieval + Groq LLM answer generation
├── requirements.txt      # Python dependencies
├── pdfs/                 # Source corpus
│   ├── adult_wellbeing.pdf
│   └── children_health.pdf
├── vector_store/         # Generated FAISS indexes (not committed; run ingest.py)
└── study/                # Empirical chunking study
    ├── configs.py        # The five chunking configurations swept
    ├── build_index.py    # Builds a FAISS store per configuration
    ├── run_eval.py       # Runs retrieval and Recall@K grading
    ├── analyze.py        # Prints the summary table and saves the plot
    ├── eval_set.jsonl    # 40 hand-labeled evaluation questions
    ├── vector_stores/    # Per-config indexes (not committed)
    └── results/
        ├── benchmark_results.json   # Raw Recall@K results
        └── recall_comparison.png    # Results plot
```

## The chunking study

### Motivation

The production app chunks each PDF at 500 words with 50 words of overlap. I wanted to check whether that default was actually a good choice for this corpus, rather than assume it, so I built a small empirical evaluation that sweeps a few chunking configurations and measures retrieval quality.

### Method

- Hand-labeled 40 evaluation questions, each with a ground-truth passage from the source PDFs.
- Swept five chunking configurations (varying chunk size and overlap).
- For each configuration, built a separate FAISS index and ran every question through retrieval.
- Scored retrieval with Recall@1, Recall@3, and Recall@5 using string-contains matching (a hit means a retrieved chunk contains the ground-truth text).

Recall is computed over the 38 answerable questions; the 2 questions labeled `not_answerable` are excluded from the recall denominator.

### Results

| Configuration | chunk size / overlap (words) | Recall@1 | Recall@3 | Recall@5 |
|---|---|---|---|---|
| small_no_overlap | 150 / 0 | 18.42% | 26.32% | 26.32% |
| **medium_overlap** | **300 / 30** | **23.68%** | **28.95%** | **28.95%** |
| baseline_current | 500 / 50 | 13.16% | 21.05% | 28.95% |
| medium_high_overlap | 500 / 150 | 21.05% | 26.32% | 28.95% |
| large_overlap | 800 / 100 | 15.79% | 26.32% | 28.95% |

![Recall comparison](study/results/recall_comparison.png)

### Key observation

`medium_overlap` (300 / 30) had the highest Recall@1 at 23.68%, ahead of the current default (`baseline_current`, 500 / 50) at 13.16%. But absolute recall was low across every configuration (under 30% at all values of K), which suggests the retrieval bottleneck is not simply chunk size. On this small set, chunking choice moved Recall@1 by roughly 10 points but left most questions unretrieved regardless.

Full methodology, dataset description, and discussion are in [`study/README.md`](study/README.md).

## Limitations

This is a small first study. Its results describe this corpus and setup only.

- **Small sample.** n = 40 questions (38 used for recall). Differences between configurations may not be statistically significant, and the plot should be read as suggestive, not conclusive.
- **Narrow, synthetic corpus.** Only two PDFs — AI-generated medical reference guides (see [Corpus](#corpus)) — one domain, and one embedding model. The findings do not generalize beyond this corpus, and the corpus itself is synthetic rather than authoritative.
- **Coarse grading.** String-contains matching misses correct paraphrases and near-miss retrievals, so it likely understates true retrieval quality and adds noise to the comparison.
- **Retrieval only.** The study measures retrieval, not end-to-end answer generation. Answer correctness and faithfulness are not evaluated.
- **Low absolute recall.** Because recall was low across all configurations, the more promising next step is probably a change in retrieval method — hybrid retrieval (BM25 + dense) or a cross-encoder reranker — rather than further chunking tuning.

## Author

Fawwaz Adil — [fawwaz.adil21@gmail.com](mailto:fawwaz.adil21@gmail.com)

## License

Released under the MIT License. See [LICENSE](LICENSE).
