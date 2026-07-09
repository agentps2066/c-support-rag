"""
vector_store package
====================
Provides utilities for building and loading the FAISS vector store
used by the GigaCorp Customer Support RAG Agent.

Modules:
    build_index: Script to chunk the FAQ document and persist the FAISS index.
    retriever:   Factory that loads the persisted index and returns a retriever.
"""
