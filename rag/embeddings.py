# rag/embeddings.py
import pickle
from sentence_transformers import SentenceTransformer

def embed_chunks(chunks, model_name="sentence-transformers/all-MiniLM-L6-v2"):
    model = SentenceTransformer(model_name)
    texts = [c.text for c in chunks]
    embeddings = model.encode(texts, show_progress_bar=True)
    return embeddings

def save_embeddings_and_chunks(chunks, embeddings, file_path="data/embeddings.pkl"):
    """Save both chunks and embeddings in one file"""
    with open(file_path, "wb") as f:
        pickle.dump({"chunks": chunks, "embeddings": embeddings}, f)
    print(f"Saved chunks + embeddings to {file_path}")

def load_embeddings_and_chunks(file_path="data/embeddings.pkl"):
    with open(file_path, "rb") as f:
        data = pickle.load(f)
    return data["chunks"], data["embeddings"]
