"""
Load FAISS index and return a retriever.
"""

from pathlib import Path
from typing import Optional

from langchain_community.vectorstores import FAISS
from langchain_core.retrievers import BaseRetriever
from langchain_google_genai import GoogleGenerativeAIEmbeddings

_HERE = Path(__file__).resolve().parent
INDEX_DIR = _HERE / "faiss_index"

_faiss_store: Optional[FAISS] = None


def _load_store() -> FAISS:
    """Load the FAISS vector store from disk."""
    global _faiss_store

    if _faiss_store is not None:
        return _faiss_store

    if not INDEX_DIR.exists():
        raise FileNotFoundError(
            f"FAISS index not found at '{INDEX_DIR}'. Please build it first with: "
            "python -m vector_store.build_index"
        )

    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-2")
    _faiss_store = FAISS.load_local(
        folder_path=str(INDEX_DIR),
        embeddings=embeddings,
        allow_dangerous_deserialization=True,
    )
    return _faiss_store


def get_retriever(k: int = 4) -> BaseRetriever:
    """Return a retriever for similarity search."""
    store = _load_store()
    return store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k},
    )

