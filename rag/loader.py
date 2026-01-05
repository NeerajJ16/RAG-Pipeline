# rag/loader.py
from pathlib import Path
from dataclasses import dataclass
from typing import List

@dataclass
class Document:
    text: str
    filename: str
    path: str
    domain: str

SUPPORTED_EXTENSIONS = [".txt", ".md", ".html"]

def load_documents(base_path: str) -> List[Document]:
    """
    Recursively loads all supported documents from base_path.
    Each subfolder is treated as a 'domain'.
    """
    base_path = Path(base_path)
    if not base_path.exists():
        raise FileNotFoundError(f"Path {base_path} does not exist")

    documents = []

    for domain_dir in base_path.iterdir():
        if domain_dir.is_dir():
            domain = domain_dir.name
            for file_path in domain_dir.rglob("*"):
                if file_path.suffix.lower() in SUPPORTED_EXTENSIONS:
                    try:
                        text = file_path.read_text(encoding="utf-8")
                    except UnicodeDecodeError:
                        # fallback if utf-8 fails
                        text = file_path.read_text(encoding="latin-1")
                    documents.append(Document(
                        text=text,
                        filename=file_path.name,
                        path=str(file_path),
                        domain=domain
                    ))

    return documents
