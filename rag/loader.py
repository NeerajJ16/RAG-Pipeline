from dataclasses import dataclass
from pathlib import Path
from typing import List, Dict
import os
from bs4 import BeautifulSoup


@dataclass
class Document:
    text: str
    metadata: Dict


def load_file(file_path: Path) -> str:
    """
    Extract text from a single file.
    """
    if file_path.suffix.lower() in [".md", ".txt"]:
        return file_path.read_text(encoding="utf-8", errors="ignore")

    if file_path.suffix.lower() == ".html":
        html = file_path.read_text(encoding="utf-8", errors="ignore")
        soup = BeautifulSoup(html, "html.parser")
        return soup.get_text(separator=" ", strip=True)

    return ""


def load_documents(data_dir: str) -> List[Document]:
    documents = []

    base_path = Path(data_dir)

    for domain in os.listdir(base_path):
        domain_path = base_path / domain

        if not domain_path.is_dir():
            continue

        for file_path in domain_path.rglob("*"):
            if file_path.suffix.lower() not in [".md", ".txt", ".html"]:
                continue

            text = load_file(file_path)

            if not text.strip():
                continue

            metadata = {
                "domain": domain,
                "filename": file_path.name,
                "path": str(file_path).replace("\\", "/"),
            }

            documents.append(Document(text=text, metadata=metadata))

    return documents



