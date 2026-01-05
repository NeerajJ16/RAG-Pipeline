from rag.loader import load_documents

docs = load_documents("data/raw")
print(f"Total documents loaded: {len(docs)}") 

for i, d in enumerate(docs[:10], 1):
    print(f"Document {i}:")
    print("  Domain   :", d.domain)
    print("  Source   :", d.path)
    print("  Filename :", d.filename)
    print("  Text preview:", d.text[:100].replace("\n", " ") + "...")
    print("---")
