"""
Ingest gigacorp_faq.txt, split it into chunks, embed, and build a local FAISS index.
"""

import re
import sys
from pathlib import Path
from typing import List

from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from dotenv import load_dotenv

load_dotenv()

# Setup paths relative to script root
_HERE = Path(__file__).resolve().parent
_PROJECT_ROOT = _HERE.parent

DATA_DIR = _PROJECT_ROOT / "data"
INDEX_DIR = _HERE / "faiss_index"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 100

_SECTION_RE = re.compile(r"##\s*Section:\s*(.+)", re.IGNORECASE)


def _extract_section(text: str, default_name: str) -> str:
    match = _SECTION_RE.search(text)
    if match:
        return match.group(1).strip()
    return default_name


def build_index() -> None:
    if not DATA_DIR.exists():
        raise FileNotFoundError(f"Data directory not found at '{DATA_DIR}'")

    # Find all .txt and .pdf files in data folder
    supported_extensions = [".txt", ".pdf"]
    files = [p for p in DATA_DIR.iterdir() if p.suffix.lower() in supported_extensions]

    if not files:
        raise ValueError(f"No .txt or .pdf files found in '{DATA_DIR}'")

    all_chunks: List[Document] = []
    chunk_counter = 0

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    for file_path in files:
        print(f"Loading document: {file_path.name}")
        
        if file_path.suffix.lower() == ".txt":
            loader = TextLoader(str(file_path), encoding="utf-8")
        else:
            loader = PyPDFLoader(str(file_path))
            
        try:
            documents = loader.load()
        except Exception as e:
            print(f"Error loading {file_path.name}: {e}. Skipping.", file=sys.stderr)
            continue

        chunks = splitter.split_documents(documents)
        
        # Attach metadata to chunks from this file
        default_section = file_path.stem.replace("_", " ").title() # E.g. "gigacorp_faq" -> "Gigacorp Faq"
        for chunk in chunks:
            section = _extract_section(chunk.page_content, default_section)
            chunk.metadata.update(
                {
                    "source": file_path.name,
                    "chunk_id": chunk_counter,
                    "section": section,
                }
            )
            chunk_counter += 1
            
        all_chunks.extend(chunks)

    if not all_chunks:
        raise ValueError("No chunks created from the documents. Verify files are not empty.")

    print(f"Total chunks created: {len(all_chunks)}")
    print("Embedding chunks using gemini-embedding-2...")
    
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-2")
    faiss_store = FAISS.from_documents(all_chunks, embeddings)

    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    faiss_store.save_local(str(INDEX_DIR))

    print(f"FAISS index built and saved to '{INDEX_DIR}' ({len(all_chunks)} chunks).")


if __name__ == "__main__":
    try:
        build_index()
    except Exception as exc:
        print(f"Error building index: {exc}", file=sys.stderr)
        sys.exit(1)

