"""Minimal RAG pipeline contract.

This implementation uses lexical overlap so tests and demos can run before a
vector database is wired in. The interface can later be backed by Chroma,
FAISS, Databricks Vector Search, or another store.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Document:
    doc_id: str
    text: str
    source: str = "local"


class SimpleRagPipeline:
    def __init__(self, documents: list[Document] | None = None, top_k: int = 3) -> None:
        self.documents = documents or []
        self.top_k = top_k

    def add_documents(self, documents: list[Document]) -> None:
        self.documents.extend(documents)

    def retrieve(self, query: str) -> list[Document]:
        query_terms = set(query.lower().split())
        scored: list[tuple[int, Document]] = []
        for document in self.documents:
            score = len(query_terms & set(document.text.lower().split()))
            scored.append((score, document))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [document for score, document in scored[: self.top_k] if score > 0]

    def answer(self, query: str) -> tuple[str, list[str]]:
        contexts = self.retrieve(query)
        if not contexts:
            return "Nao encontrei contexto suficiente para responder com seguranca.", []
        context_texts = [document.text for document in contexts]
        answer = "Resposta baseada nos contextos recuperados: " + " ".join(context_texts[:2])
        return answer, context_texts


def load_documents_from_directory(directory: Path) -> list[Document]:
    """Load Markdown/text files as RAG documents."""
    documents: list[Document] = []
    for path in sorted(directory.glob("*")):
        if path.suffix.lower() not in {".md", ".txt"} or not path.is_file():
            continue
        documents.append(Document(doc_id=path.stem, text=path.read_text(encoding="utf-8"), source=str(path)))
    return documents


def build_rag_from_directory(directory: Path, top_k: int = 3) -> SimpleRagPipeline:
    """Build a simple RAG pipeline from local documents."""
    return SimpleRagPipeline(load_documents_from_directory(directory), top_k=top_k)

