import fitz  # PyMuPDF
import os
import pickle
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss

PDF_DIR = "pdfs"
VECTOR_DIR = "vector_store"
os.makedirs(VECTOR_DIR, exist_ok=True)

CATEGORIES = {
    "children": "children_health.pdf",
    "adult":    "adult_wellbeing.pdf"
}

def extract_chunks(pdf_path, chunk_size=500, overlap=50):
    doc = fitz.open(pdf_path)
    full_text = ""
    for page in doc:
        full_text += page.get_text()
    words = full_text.split()
    chunks = []
    for i in range(0, len(words), chunk_size - overlap):
        chunk = " ".join(words[i:i + chunk_size])
        if chunk.strip():
            chunks.append(chunk)
    return chunks

model = SentenceTransformer("all-MiniLM-L6-v2")

for category, filename in CATEGORIES.items():
    path = os.path.join(PDF_DIR, filename)
    print(f"Processing {filename}...")
    chunks = extract_chunks(path)
    print(f"  {len(chunks)} chunks extracted")

    embeddings = model.encode(chunks, show_progress_bar=True)
    embeddings = np.array(embeddings).astype("float32")

    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings)

    faiss.write_index(index, os.path.join(VECTOR_DIR, f"{category}.index"))
    with open(os.path.join(VECTOR_DIR, f"{category}_chunks.pkl"), "wb") as f:
        pickle.dump(chunks, f)
    print(f"  Saved index for '{category}'")

print("Done! Vector store built.")