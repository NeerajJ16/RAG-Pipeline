from typing import List
from rag.loader import Document


def chunk_text(
    text: str,
    chunk_size: int = 1000, #Each chunk will be at most 1000 characters long.
    overlap: int = 200      #Each chunk will reuse the last 200 characters from the previous chunk. 
) -> List[str]:
    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        start = end - overlap

    return chunks


def chunk_documents(documents: List[Document]) -> List[Document]:
    chunked_docs = []

    for doc in documents:
        chunks = chunk_text(doc.text)

        for i, chunk in enumerate(chunks):
            metadata = doc.metadata.copy()
            metadata["chunk_id"] = i

            chunked_docs.append(
                Document(text=chunk, metadata=metadata)
            )

    return chunked_docs
