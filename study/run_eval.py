import os
import json
import pickle
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from configs import CONFIGS

BASE_VECTOR_DIR = "vector_stores"


# EVAL_SET_PATH = "eval_set.jsonl"
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
EVAL_SET_PATH = os.path.join(SCRIPT_DIR, "eval_set.jsonl")


RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)

model = SentenceTransformer("all-MiniLM-L6-v2")

def load_eval_set():
    eval_set = []
    with open(EVAL_SET_PATH, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                eval_set.append(json.loads(line.strip()))
    print(f"[DEBUG] Loaded {len(eval_set)} questions from {EVAL_SET_PATH}")
    return eval_set

def evaluate_config(config):
    config_name = config["name"]
    vector_dir = os.path.join(BASE_VECTOR_DIR, config_name)
    eval_set = load_eval_set()
    
    # Load stores
    indexes, chunks_db = {}, {}
    for cat in ["children", "adult"]:
        indexes[cat] = faiss.read_index(os.path.join(vector_dir, f"{cat}.index"))
        with open(os.path.join(vector_dir, f"{cat}_chunks.pkl"), "rb") as f:
            chunks_db[cat] = pickle.load(f)

    results = []
    hits = {1: 0, 3: 0, 5: 0}
    total_valid_q = 0

    for q in eval_set:
        if q["question_type"] == "not_answerable":
            continue  # Skip unanswerable queries for recall calculation
        
        total_valid_q += 1
        cat = q["category"]
        query = q["question"]
        gt_text = q["ground_truth_text"].lower()

        embedding = model.encode([query]).astype("float32")
        _, indices = indexes[cat].search(embedding, 5)
        retrieved_chunks = [chunks_db[cat][i] for i in indices[0]]

        # Check hits at K=1, 3, 5
        hit_at_k = {1: False, 3: False, 5: False}
        for k in [1, 3, 5]:
            sub_chunks = retrieved_chunks[:k]
            # Simple fuzzy/substring check
            if any(gt_text[:30].strip() in chunk.lower() for chunk in sub_chunks):
                hit_at_k[k] = True

        for k in [1, 3, 5]:
            if hit_at_k[k]:
                hits[k] += 1

        results.append({
            "id": q["id"],
            "type": q["question_type"],
            "hit_at_1": hit_at_k[1],
            "hit_at_3": hit_at_k[3],
            "hit_at_5": hit_at_k[5]
        })

    summary = {
        "config": config_name,
        "recall_at_1": round(hits[1] / total_valid_q, 4),
        "recall_at_3": round(hits[3] / total_valid_q, 4),
        "recall_at_5": round(hits[5] / total_valid_q, 4),
        "details": results
    }
    return summary

def main():
    all_summaries = []
    for cfg in CONFIGS:
        print(f"Running evaluation for {cfg['name']}...")
        summary = evaluate_config(cfg)
        all_summaries.append(summary)
        print(f"  Recall@1: {summary['recall_at_1']} | Recall@3: {summary['recall_at_3']} | Recall@5: {summary['recall_at_5']}")

    with open(os.path.join(RESULTS_DIR, "benchmark_results.json"), "w") as f:
        json.dump(all_summaries, f, indent=2)

    print(f"\nBenchmark completed! Saved output to {RESULTS_DIR}/benchmark_results.json")


if __name__ == "__main__":
    main()