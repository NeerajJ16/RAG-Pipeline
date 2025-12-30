import requests
from typing import List
from rag.loader import Document

OLLAMA_EMBED_URL = "http://localhost:11434/api/embeddings"
EMBED_MODEL = "nomic-embed-text"


def embed_text(text: str) -> List[float]:
    """
    Generate an embedding for a single piece of text using Ollama.
    """
    payload = {
        "model": EMBED_MODEL,
        "prompt": text
    }

    response = requests.post(OLLAMA_EMBED_URL, json=payload)
    response.raise_for_status()

    return response.json()["embedding"]

def embed_documents(documents: List[Document]) -> List[dict]:
    """
    Embed a list of Documents and return vectors with metadata.
    """
    embedded_docs = []

    for i, doc in enumerate(documents):
        embedding = embed_text(doc.text)

        embedded_docs.append({
            "embedding": embedding,
            "metadata": doc.metadata,
            "text": doc.text
        })

        if i % 100 == 0:
            print(f"Embedded {i} chunks")

    return embedded_docs
