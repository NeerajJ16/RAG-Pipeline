# rag/run_chunker.py
from rag.loader import load_documents
from rag.chunker import chunk_documents, save_chunks

PROCESSED_DIR = "data/processed"

# 1️⃣ Load processed documents
docs = load_documents(PROCESSED_DIR)
print(f"Total processed documents loaded: {len(docs)}")

# 2️⃣ Chunk documents
chunks = chunk_documents(docs, max_tokens=300, overlap=50)
print(f"Total chunks created: {len(chunks)}")

# 3️⃣ Save chunks
save_chunks(chunks)
