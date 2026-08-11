import os
import json
import matplotlib.pyplot as plt
import pandas as pd

RESULTS_PATH = "results/benchmark_results.json"

def analyze_results():
    with open(RESULTS_PATH, "r") as f:
        data = json.load(f)

    # Convert summaries to a clean pandas DataFrame
    summary_list = []
    for entry in data:
        summary_list.append({
            "Config": entry["config"],
            "Recall@1": entry["recall_at_1"],
            "Recall@3": entry["recall_at_3"],
            "Recall@5": entry["recall_at_5"],
        })
    df = pd.DataFrame(summary_list)
    
    print("\n--- Summary Performance Table ---")
    print(df.to_string(index=False))

    # Plot Recall Metrics across Configs
    plt.figure(figsize=(10, 6))
    x = df["Config"]
    plt.plot(x, df["Recall@1"], marker='o', label="Recall@1", linewidth=2)
    plt.plot(x, df["Recall@3"], marker='s', label="Recall@3", linewidth=2)
    plt.plot(x, df["Recall@5"], marker='^', label="Recall@5", linewidth=2)
    
    plt.title("RAG Retrieval Recall Across Chunking Strategies", fontsize=14)
    plt.xlabel("Chunk Configuration", fontsize=12)
    plt.ylabel("Recall Score", fontsize=12)
    plt.xticks(rotation=15)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    
    os.makedirs("results", exist_ok=True)
    plt.savefig("results/recall_comparison.png")
    print("\nPlot saved successfully to results/recall_comparison.png!")

if __name__ == "__main__":
    analyze_results()