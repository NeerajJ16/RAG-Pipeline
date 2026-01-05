from rag.retrieval import retrieve_top_k

query = "What is python?"

results = retrieve_top_k(query, k=5)

for i, r in enumerate(results):
    print(f"\n--- Result {i+1} ---")
    print(f"Score: {r['score']:.4f}")
    print(f"File: {r['filename']}")
    print(f"Text: {r['text'][:300]}...")
