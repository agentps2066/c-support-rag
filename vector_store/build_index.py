"""
Ingest gigacorp_faq.txt, split it into chunks, embed, and build a local FAISS index.
"""

import re
import sys
from pathlib import Path
from typing import List

from langchain_community.document_loaders import TextLoader
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from dotenv import load_dotenv

load_dotenv()

# Setup paths relative to script root
_HERE = Path(__file__).resolve().parent
_PROJECT_ROOT = _HERE.parent

FAQ_PATH = _PROJECT_ROOT / "data" / "gigacorp_faq.txt"
INDEX_DIR = _HERE / "faiss_index"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 100

_SECTION_RE = re.compile(r"##\s*Section:\s*(.+)", re.IGNORECASE)


def _extract_section(text: str) -> str:
    match = _SECTION_RE.search(text)
    if match:
        return match.group(1).strip()
    return "General"


def _attach_metadata(chunks: List[Document]) -> List[Document]:
    for i, chunk in enumerate(chunks):
        section = _extract_section(chunk.page_content)
        chunk.metadata.update(
            {
                "source": FAQ_PATH.name,
                "chunk_id": i,
                "section": section,
            }
        )
    return chunks


def build_index() -> None:
    if not FAQ_PATH.exists():
        raise FileNotFoundError(f"FAQ file not found at '{FAQ_PATH}'")

    print(f"Loading document: {FAQ_PATH}")
    loader = TextLoader(str(FAQ_PATH), encoding="utf-8")
    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documents)

    if not chunks:
        raise ValueError("Text splitter produced 0 chunks.")

    chunks = _attach_metadata(chunks)
    print(f"Total chunks created: {len(chunks)}")

    print("Embedding chunks using gemini-embedding-2...")
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-2")
    faiss_store = FAISS.from_documents(chunks, embeddings)

    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    faiss_store.save_local(str(INDEX_DIR))

    print(f"FAISS index built and saved to '{INDEX_DIR}' ({len(chunks)} chunks).")


if __name__ == "__main__":
    try:
        build_index()
    except Exception as exc:
        print(f"Error building index: {exc}", file=sys.stderr)
        sys.exit(1)

