"""
LangGraph-based RAG pipeline with conversational memory for GigaCorp.
"""

from __future__ import annotations

import os
from typing import TypedDict

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, START, StateGraph

from backend.prompts import CONDENSE_QUESTION_PROMPT, RAG_SYSTEM_PROMPT
from vector_store.retriever import get_retriever

load_dotenv()

_LLM: ChatGoogleGenerativeAI | None = None


def _get_llm() -> ChatGoogleGenerativeAI:
    global _LLM
    if _LLM is None:
        _LLM = ChatGoogleGenerativeAI(
            model="gemini-3.1-flash-lite",
            temperature=0,
        )
    return _LLM


class GraphState(TypedDict):
    messages: list
    question: str
    standalone_question: str
    context: list
    answer: str
    sources: list[str]


def condense_question(state: GraphState) -> dict:
    """Rewrite user's question to resolve pronouns if prior chat history exists."""
    raw_question: str = state["question"]
    history: list = state.get("messages", [])

    prior_turns = [
        msg
        for msg in history
        if isinstance(msg, (HumanMessage, AIMessage))
        and not (isinstance(msg, HumanMessage) and msg.content == raw_question)
    ]

    # First turn
    if not prior_turns:
        return {"standalone_question": raw_question}

    # Reformulate question using history
    condense_chain = CONDENSE_QUESTION_PROMPT | _get_llm()
    result = condense_chain.invoke(
        {
            "chat_history": prior_turns,
            "question": raw_question,
        }
    )
    return {"standalone_question": result.content.strip()}


def retrieve(state: GraphState) -> dict:
    """Fetch relevant documents for the standalone question."""
    standalone_question: str = state["standalone_question"]
    retriever = get_retriever(k=4)
    docs = retriever.invoke(standalone_question)
    return {"context": docs if docs else []}


def _format_context(docs: list) -> tuple[str, list[str]]:
    """Format documents for prompt injection and extract citation sources."""
    if not docs:
        return "No relevant information was found.", []

    context_parts: list[str] = []
    sources: list[str] = []

    for idx, doc in enumerate(docs, start=1):
        meta = doc.metadata if hasattr(doc, "metadata") and doc.metadata else {}
        section: str = (
            meta.get("section")
            or meta.get("source")
            or "General"
        )
        chunk_id: str = str(meta.get("chunk_id") or idx)
        context_parts.append(f"[Section: {section}, Chunk {chunk_id}]\n{doc.page_content.strip()}")
        sources.append(f"Section: {section}, Chunk {chunk_id}")

    return "\n\n".join(context_parts), sources


def generate(state: GraphState) -> dict:
    """Generate grounded response using retrieved context and conversation history."""
    docs: list = state.get("context", [])
    history: list = state.get("messages", [])
    standalone_question: str = state["standalone_question"]

    context_str, sources = _format_context(docs)
    system_content: str = RAG_SYSTEM_PROMPT.format(context=context_str)
    system_msg = SystemMessage(content=system_content)

    prior_turns = [
        msg
        for msg in history
        if isinstance(msg, (HumanMessage, AIMessage))
        and not (
            isinstance(msg, HumanMessage) and msg.content == state.get("question", "")
        )
    ]

    current_turn = HumanMessage(content=standalone_question)
    full_messages = [system_msg, *prior_turns, current_turn]

    response = _get_llm().invoke(full_messages)
    return {"answer": response.content.strip(), "sources": sources}


def build_graph():
    """Compile the LangGraph workflow."""
    workflow = StateGraph(GraphState)

    workflow.add_node("condense_question", condense_question)
    workflow.add_node("retrieve", retrieve)
    workflow.add_node("generate", generate)

    workflow.add_edge(START, "condense_question")
    workflow.add_edge("condense_question", "retrieve")
    workflow.add_edge("retrieve", "generate")
    workflow.add_edge("generate", END)

    return workflow.compile()


def run_query(graph, question: str, messages: list) -> dict:
    """Primary execution entry point for querying the RAG pipeline."""
    if not isinstance(question, str) or not question.strip():
        return {
            "answer": "Please provide a valid question.",
            "sources": [],
        }

    initial_state: GraphState = {
        "messages": messages or [],
        "question": question.strip(),
        "standalone_question": "",
        "context": [],
        "answer": "",
        "sources": [],
    }

    final_state = graph.invoke(initial_state)
    return {
        "answer": final_state.get("answer", ""),
        "sources": final_state.get("sources", []),
    }
