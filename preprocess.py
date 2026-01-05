# preprocess.py
import os
from pathlib import Path
from bs4 import BeautifulSoup
from rag.loader import load_documents
from rag.chunker import clean_text

RAW_DIR = "data/raw"
PROCESSED_DIR = "data/processed"

def preprocess_html(text: str) -> str:
    """Remove HTML tags and scripts, return clean text."""
    soup = BeautifulSoup(text, "html.parser")

    # Remove scripts and styles
    for tag in soup(["script", "style"]):
        tag.decompose()

    return clean_text(soup.get_text(separator=" "))

def preprocess_documents():
    # Ensure processed directory exists
    Path(PROCESSED_DIR).mkdir(parents=True, exist_ok=True)

    print("Loading raw documents...")
    docs = load_documents(RAW_DIR)
    print(f"Total raw documents loaded: {len(docs)}")

    for doc in docs:
        text = doc.text
        if doc.filename.endswith(".html"):
            text = preprocess_html(text)
        else:
            text = clean_text(text)

        # Save the cleaned text to processed folder
        domain_path = Path(PROCESSED_DIR) / doc.domain
        domain_path.mkdir(parents=True, exist_ok=True)
        out_file = domain_path / f"{doc.filename}.txt"
        with open(out_file, "w", encoding="utf-8") as f:
            f.write(text)

        print(f"Processed: {doc.filename}")

    print("All documents preprocessed and saved in 'data/processed'.")

if __name__ == "__main__":
    preprocess_documents()
