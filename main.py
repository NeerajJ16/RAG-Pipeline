import subprocess
from rag.loader import load_documents
from rag.chunker import chunk_documents
from rag.embedder import embed_text
from rag.vectorstore import VectorStore
from rag.retriever import Retriever
from time import time

def embed_documents_with_progress(chunks):
    """
    Embed all chunks and show progress.
    Returns a list of dicts: {"embedding": ..., "metadata": ..., "text": ...}
    """
    embedded = []
    total = len(chunks)
    start_time = time()

    for i, chunk in enumerate(chunks):
        embedding = embed_text(chunk.text)
        embedded.append({
            "embedding": embedding,
            "metadata": chunk.metadata,
            "text": chunk.text
        })

        # Progress display
        elapsed = time() - start_time
        print(f"Embedded {i+1}/{total} chunks - elapsed {elapsed:.1f}s", end="\r")

    print("\nAll chunks embedded!")
    return embedded

def query_llama(prompt: str) -> str:
    """
    Run local Llama3.1 model via ollama CLI and return output
    """
    result = subprocess.run(
        ["ollama", "run", "llama3.1:8b", "-p", prompt],
        capture_output=True, text=True
    )
    return result.stdout.strip()

if __name__ == "__main__":
    # --- Step 1: Load and chunk documents ---
    print("Loading documents...")
    docs = load_documents("data/raw")
    print(f"Total documents loaded: {len(docs)}")

    chunks = chunk_documents(docs)
    print(f"Total chunks: {len(chunks)}")

    # --- Step 2: Select domain ---
    domain_to_embed = "python"  # Change to "Docker", "FastAPI", etc.
    domain_chunks = [c for c in chunks if c.metadata["domain"].lower() == domain_to_embed.lower()]
    print(f"Total chunks in domain '{domain_to_embed}': {len(domain_chunks)}")

    # --- Step 3: Embed chunks ---
    embedded = embed_documents_with_progress(domain_chunks)
    vectors = [e["embedding"] for e in embedded]
    metadatas = [e["metadata"] for e in embedded]
    texts = [e["text"] for e in embedded]

    # --- Step 4: Create vector store ---
    dim = len(vectors[0])
    store = VectorStore(dim=dim)
    store.add_vectors(vectors, metadatas, texts)

    # --- Step 5: Initialize retriever ---
    retriever = Retriever(store)

    # --- Step 6: User query ---
    query = "What is Python?"  # Change your query here
    print(f"\nUser query: {query}")

    # Retrieve top-k relevant chunks
    top_k = 5
    results = retriever.retrieve(query, top_k=top_k)

    print("\nRetrieved chunks:")
    for i, r in enumerate(results):
        print(f"Chunk {i+1} (Distance: {r['distance']:.2f})")
        print("Metadata:", r["metadata"])
        print("Text snippet:", r["text"][:300], "...\n")

    # --- Step 7: Generate answer via Llama ---
    # Build a clear prompt for grounded answers with sources
    retrieved_texts = "\n\n".join(
        [f"[Source: {r['metadata']['filename']}]\n{r['text']}" for r in results]
    )

    prompt = (
        "You are an expert Python instructor. Answer the following question using ONLY the context below.\n"
        "Cite the source filename for each fact you mention.\n\n"
        f"Context:\n{retrieved_texts}\n\n"
        f"Question: {query}\nAnswer:"
    )

    print("Querying Llama3.1...\n")
    answer = query_llama(prompt)

    print("\n=== Answer ===")
    print(answer)
