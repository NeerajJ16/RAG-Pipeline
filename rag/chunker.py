# rag/chunker.py
from typing import List
from dataclasses import dataclass
from transformers import AutoTokenizer
import re
import pickle
import os

@dataclass
class DocumentChunk:
    domain: str
    filename: str
    chunk_id: int
    text: str

def clean_text(text: str) -> str:
    """Basic cleaning: remove extra whitespace and weird characters."""
    text = re.sub(r"\s+", " ", text)  # collapse whitespace
    return text.strip()

def chunk_text_token_based(
    text: str, tokenizer, max_tokens: int = 300, overlap: int = 50
) -> List[str]:
    """Split text into chunks based on tokens."""
    tokens = tokenizer.encode(text, add_special_tokens=False, truncation=True)
    chunks = []
    start = 0
    while start < len(tokens):
        end = start + max_tokens
        chunk_tokens = tokens[start:end]
        chunk_text = tokenizer.decode(chunk_tokens)
        chunks.append(clean_text(chunk_text))
        start += max_tokens - overlap
    return chunks

def chunk_documents(documents: List, max_tokens: int = 300, overlap: int = 50) -> List[DocumentChunk]:
    """Create token-based chunks from a list of documents."""
    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
    all_chunks = []
    for doc_id, doc in enumerate(documents):
        text_chunks = chunk_text_token_based(doc.text, tokenizer, max_tokens, overlap)
        for i, chunk_text in enumerate(text_chunks):
            all_chunks.append(DocumentChunk(
                domain=doc.domain,
                filename=doc.filename,
                chunk_id=i,
                text=chunk_text
            ))
    return all_chunks

def save_chunks(chunks: List[DocumentChunk], file_path="data/chunks.pkl"):
    """Save the list of DocumentChunk objects to a pickle file."""
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    with open(file_path, "wb") as f:
        pickle.dump(chunks, f)
    print(f"Chunks saved to {file_path}")

def load_chunks(file_path="data/chunks.pkl") -> List[DocumentChunk]:
    """Load chunks from a pickle file."""
    with open(file_path, "rb") as f:
        chunks = pickle.load(f)
    print(f"Chunks loaded from {file_path}, total: {len(chunks)}")
    return chunks
