import os
import pickle
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

VECTOR_DIR = "vector_store"
model = SentenceTransformer("all-MiniLM-L6-v2")
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

_indexes = {}
_chunks = {}

def _load(category):
    if category not in _indexes:
        _indexes[category] = faiss.read_index(
            os.path.join(VECTOR_DIR, f"{category}.index"))
        with open(os.path.join(VECTOR_DIR, f"{category}_chunks.pkl"), "rb") as f:
            _chunks[category] = pickle.load(f)

def retrieve(query, category, top_k=4):
    _load(category)
    embedding = model.encode([query]).astype("float32")
    distances, indices = _indexes[category].search(embedding, top_k)
    return [_chunks[category][i] for i in indices[0]]

def answer(query, category):
    context_chunks = retrieve(query, category)
    context = "\n\n---\n\n".join(context_chunks)

    system_prompt = (
        "You are a helpful medical information assistant. "
        "Answer the user's question using ONLY the context provided below. "
        "If the context does not contain the answer, say so honestly. "
        "Do not make up medical information. Always recommend consulting a real doctor.\n\n"
        f"CONTEXT:\n{context}"
    )

    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": query}
        ],
        max_tokens=512
    )
    answer_text = response.choices[0].message.content
    return answer_text, context_chunks