# rag/query_faiss.py

import pickle
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss

FAISS_INDEX_FILE = "data/faiss_index.index"
CHUNKS_FILE = "data/faiss_chunks.pkl"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Load the FAISS index
index = faiss.read_index(FAISS_INDEX_FILE)

# Load the chunks
with open(CHUNKS_FILE, "rb") as f:
    chunks = pickle.load(f)

# Load the embedding model
model = SentenceTransformer(EMBEDDING_MODEL)

def query_faiss(user_query, top_k=5):
    # Step 1: Embed the user query
    query_vector = model.encode([user_query])
    
    # Step 2: Search FAISS index
    distances, indices = index.search(np.array(query_vector).astype("float32"), top_k)
    
    # Step 3: Retrieve corresponding text chunks
    results = []
    for i, idx in enumerate(indices[0]):
        chunk = chunks[idx]
        results.append({
            "chunk_id": chunk.chunk_id,
            "filename": chunk.filename,
            "text": chunk.text,
            "score": float(distances[0][i])
        })
    return results

if __name__ == "__main__":
    user_query = input("Enter your query: ")
    top_results = query_faiss(user_query)
    
    print("\nTop Results:")
    for r in top_results:
        print(f"\nFilename: {r['filename']}, Chunk ID: {r['chunk_id']}, Score: {r['score']:.4f}")
        print(f"Text preview: {r['text'][:300]}...")
