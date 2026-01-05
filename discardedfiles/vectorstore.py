# rag/vectorstore_faiss.py

import pickle
import faiss
import numpy as np
from rag.chunker import DocumentChunk

VECTOR_FILE = "data/faiss_index.index"
EMBEDDINGS_FILE = "data/embeddings.pkl"

def create_faiss_index():
    # Load chunks and embeddings
    with open(EMBEDDINGS_FILE, "rb") as f:
        data = pickle.load(f)

    chunks = data["chunks"]
    embeddings = data["embeddings"].astype("float32")  # faiss requires float32

    print(f"Total chunks: {len(chunks)}, Embeddings shape: {embeddings.shape}")

    # Create FAISS index
    d = embeddings.shape[1]  # dimension
    index = faiss.IndexFlatL2(d)  # L2 distance
    index.add(embeddings)

    # Save index and chunks
    faiss.write_index(index, VECTOR_FILE)
    with open("data/faiss_chunks.pkl", "wb") as f:
        pickle.dump(chunks, f)

    print(f"FAISS index saved at {VECTOR_FILE}")

def query_faiss_index(query_embedding, top_k=5):
    # Load index and chunks
    index = faiss.read_index(VECTOR_FILE)
    with open("data/faiss_chunks.pkl", "rb") as f:
        chunks = pickle.load(f)

    query_embedding = np.array([query_embedding], dtype="float32")
    D, I = index.search(query_embedding, top_k)  # distances and indices

    results = [chunks[i].text for i in I[0]]
    return results

if __name__ == "__main__":
    create_faiss_index()
