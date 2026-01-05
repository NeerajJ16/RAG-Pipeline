# tests/test_embeddings.py
import os
import pickle
from rag.chunker import chunk_documents, DocumentChunk
from rag.loader import load_documents
from rag.embeddings import embed_chunks, save_embeddings_and_chunks, load_embeddings_and_chunks

PROCESSED_DIR = "data/processed"
EMBEDDINGS_FILE = "data/embeddings.pkl"

def test_embeddings_pipeline():
    # Step 1: Load processed documents
    docs = load_documents(PROCESSED_DIR)
    print(f"Total processed documents loaded: {len(docs)}")

    # Step 2: Chunk documents
    chunks = chunk_documents(docs, max_tokens=300, overlap=50)
    print(f"Total chunks created: {len(chunks)}")

    # Optional: Save chunks separately (if you want)
    # with open("data/chunks.pkl", "wb") as f:
    #     pickle.dump(chunks, f)
    #     print("Chunks saved to data/chunks.pkl")

    # Step 3: Generate embeddings
    embeddings = embed_chunks(chunks)
    print(f"Embeddings shape: {embeddings.shape}")

    # Step 4: Save chunks + embeddings together
    save_embeddings_and_chunks(chunks, embeddings, EMBEDDINGS_FILE)

    # Step 5: Load back to verify
    loaded_chunks, loaded_embeddings = load_embeddings_and_chunks(EMBEDDINGS_FILE)
    print(f"Loaded chunks: {len(loaded_chunks)}")
    print(f"Loaded embeddings shape: {loaded_embeddings.shape}")

    # Quick preview of first chunk
    print("First chunk preview:")
    print(loaded_chunks[0].text[:200])

if __name__ == "__main__":
    test_embeddings_pipeline()
