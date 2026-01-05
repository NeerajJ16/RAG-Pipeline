# rag/retrieval.py

import numpy as np
from sentence_transformers import SentenceTransformer
from rag.embeddings import load_embeddings_and_chunks


EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


def retrieve_top_k(query, k=5):
    # Load saved data
    chunks, embeddings = load_embeddings_and_chunks()

    # Load embedding model
    model = SentenceTransformer(EMBEDDING_MODEL)

    # Embed query
    query_embedding = model.encode(query)

    # Compute similarities
    scores = [
        cosine_similarity(query_embedding, emb)
        for emb in embeddings
    ]

    # Get top-k indices
    top_indices = np.argsort(scores)[::-1][:k]

    # Return top chunks
    results = []
    for idx in top_indices:
        chunk = chunks[idx]
        results.append({
            "score": scores[idx],
            "filename": chunk.filename,
            "text": chunk.text
        })

    return results
