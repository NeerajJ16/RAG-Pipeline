import faiss
import numpy as np
from typing import List, Dict

class VectorStore:
    def __init__(self, dim: int):
        """
        Initialize FAISS index.
        :param dim: Dimension of embedding vectors (e.g., 768)
        """
        self.dim = dim
        self.index = faiss.IndexFlatL2(dim)
        self.data = []  # store dicts with metadata + text

    def add_vectors(self, vectors: List[List[float]], metadatas: List[Dict], texts: List[str]):
        """
        Add vectors, metadata, and text to the index
        """
        np_vectors = np.array(vectors).astype('float32')
        self.index.add(np_vectors)
        for meta, text in zip(metadatas, texts):
            self.data.append({
                "metadata": meta,
                "text": text
            })

    def search(self, query_vector: List[float], top_k: int = 3):
        """
        Search top-k similar vectors
        """
        np_query = np.array([query_vector]).astype('float32')
        distances, indices = self.index.search(np_query, top_k)

        results = []
        for dist, idx in zip(distances[0], indices[0]):
            results.append({
                "distance": float(dist),
                "metadata": self.data[idx]["metadata"],
                "text": self.data[idx]["text"]
            })
        return results
