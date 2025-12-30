from typing import List, Dict
from rag.embedder import embed_text
from rag.vectorstore import VectorStore

class Retriever:
    def __init__(self, vector_store: VectorStore):
        self.store = vector_store

    def retrieve(self, query: str, top_k: int = 3) -> List[Dict]:
        """
        Given a query, return top-k relevant chunks with metadata and text
        """
        query_vector = embed_text(query)
        results = self.store.search(query_vector, top_k=top_k)
        # No additional lookup needed, text is already included
        return results
