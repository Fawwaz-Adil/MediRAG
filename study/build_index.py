import fitz  # PyMuPDF
import os
import pickle
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
from configs import CONFIGS

# Resolve the corpus relative to this script (study/build_index.py -> ../pdfs) so the
# script is portable across machines instead of relying on a hardcoded absolute path.
PDF_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pdfs")
BASE_VECTOR_DIR = "vector_stores"

CATEGORIES = {
    "children": "children_health.pdf",
    "adult": "adult_wellbeing.pdf"
}

def extract_chunks(pdf_path, chunk_size, overlap):
    doc = fitz.open(pdf_path)
    full_text = ""
    for page in doc:
        full_text += page.get_text() + "\n"
    words = full_text.split()
    chunks = []
    for i in range(0, len(words), max(1, chunk_size - overlap)):
        chunk = " ".join(words[i:i + chunk_size])
        if chunk.strip():
            chunks.append(chunk)
    return chunks

model = SentenceTransformer("all-MiniLM-L6-v2")

for cfg in CONFIGS:
    config_name = cfg["name"]
    c_size = cfg["chunk_size"]
    c_overlap = cfg["overlap"]
    
    out_dir = os.path.join(BASE_VECTOR_DIR, config_name)
    os.makedirs(out_dir, exist_ok=True)
    print(f"\n--- Building store for config: {config_name} (size={c_size}, overlap={c_overlap}) ---")

    for category, filename in CATEGORIES.items():
        pdf_path = os.path.join(PDF_DIR, filename)
        chunks = extract_chunks(pdf_path, c_size, c_overlap)
        print(f"[{category}] Extracted {len(chunks)} chunks.")

        embeddings = model.encode(chunks, show_progress_bar=False)
        embeddings = np.array(embeddings).astype("float32")

        index = faiss.IndexFlatL2(embeddings.shape[1])
        index.add(embeddings)

        faiss.write_index(index, os.path.join(out_dir, f"{category}.index"))
        with open(os.path.join(out_dir, f"{category}_chunks.pkl"), "wb") as f:
            pickle.dump(chunks, f)

print("\nDone! All sweep indexes generated.")