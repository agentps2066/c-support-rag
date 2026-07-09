"""
GigaCorp Customer Support Desk - Chat Interface
"""

import os
import sys
import subprocess

import streamlit as st
from langchain_core.messages import HumanMessage, AIMessage

# Page configuration
st.set_page_config(
    page_title="GigaCorp Support",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom theme styling
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* App Background */
.stApp {
    background-color: #0f172a;
    color: #f1f5f9;
}

/* Sidebar Styling */
[data-testid="stSidebar"] {
    background-color: #1e293b;
    border-right: 1px solid #334155;
}
[data-testid="stSidebar"] * {
    color: #e2e8f0 !important;
}

.sidebar-divider {
    border: none;
    border-top: 1px solid #334155;
    margin: 16px 0;
}

/* Brand Header */
.brand-header {
    background-color: #1e293b;
    border: 1px solid #334155;
    border-radius: 8px;
    padding: 16px;
    text-align: center;
    margin-bottom: 8px;
}
.brand-header h1 {
    font-size: 1.3rem;
    font-weight: 700;
    color: #ffffff !important;
    margin: 0;
}
.brand-header p {
    font-size: 0.75rem;
    color: #94a3b8 !important;
    margin: 4px 0 0 0;
}

/* Info Badges */
.model-badge {
    background-color: rgba(59, 130, 246, 0.1);
    border: 1px solid rgba(59, 130, 246, 0.3);
    border-radius: 6px;
    padding: 6px 12px;
    font-size: 0.72rem;
    color: #60a5fa !important;
    text-align: center;
    margin: 8px 0;
}

.status-ok {
    background-color: rgba(34, 197, 94, 0.1);
    border: 1px solid rgba(34, 197, 94, 0.3);
    border-radius: 6px;
    padding: 8px 12px;
    font-size: 0.78rem;
    color: #4ade80 !important;
}
.status-warn {
    background-color: rgba(234, 179, 8, 0.1);
    border: 1px solid rgba(234, 179, 8, 0.3);
    border-radius: 6px;
    padding: 8px 12px;
    font-size: 0.78rem;
    color: #facc15 !important;
}

/* Main Dashboard Header */
.main-header {
    background-color: #1e293b;
    border: 1px solid #334155;
    border-radius: 8px;
    padding: 24px;
    margin-bottom: 20px;
}
.main-header h1 {
    font-size: 1.8rem;
    font-weight: 700;
    color: #ffffff !important;
    margin: 0 0 4px 0;
}
.main-header p {
    font-size: 0.9rem;
    color: #94a3b8 !important;
    margin: 0;
}

/* Welcome Panel */
.welcome-card {
    background-color: #1e293b;
    border: 1px solid #334155;
    border-radius: 8px;
    padding: 24px;
    margin-bottom: 20px;
}
.welcome-card h3 {
    color: #3b82f6 !important;
    font-size: 1.15rem;
    font-weight: 600;
    margin: 0 0 12px 0;
}
.welcome-card ul {
    color: #cbd5e1 !important;
    padding-left: 20px;
    margin: 0;
}
.welcome-card ul li {
    margin: 6px 0;
    font-size: 0.9rem;
}
.welcome-card .tip {
    margin-top: 16px;
    font-size: 0.8rem;
    color: #64748b !important;
    border-top: 1px solid #334155;
    padding-top: 12px;
}

/* Source citations list */
.source-citation {
    background-color: #0f172a;
    border: 1px solid #334155;
    border-radius: 6px;
    padding: 10px;
    margin: 6px 0;
    font-size: 0.8rem;
    color: #94a3b8 !important;
    line-height: 1.4;
}
.source-citation strong {
    color: #3b82f6 !important;
}

/* Input elements */
[data-testid="stChatInput"] textarea {
    background-color: #1e293b !important;
    border: 1px solid #334155 !important;
    border-radius: 8px !important;
    color: #f1f5f9 !important;
}

.stButton > button {
    border-radius: 6px !important;
    transition: background-color 0.2s;
}

/* Custom scrollbars */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: #0f172a; }
::-webkit-scrollbar-thumb { background: #334155; border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: #475569; }
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner="Initializing graph...")
def _load_graph():
    from backend.graph import build_graph
    return build_graph()


def _index_exists() -> bool:
    index_dir = os.path.join(os.path.dirname(__file__), "vector_store", "faiss_index")
    return os.path.isdir(index_dir) and bool(os.listdir(index_dir))


# State initialization
if "messages" not in st.session_state:
    st.session_state.messages = []

if "chat_display" not in st.session_state:
    st.session_state.chat_display = []

if "graph" not in st.session_state:
    st.session_state.graph = _load_graph()

if "index_built" not in st.session_state:
    st.session_state.index_built = _index_exists()

# Sidebar Configuration
with st.sidebar:
    st.markdown(
        """
        <div class="brand-header">
            <h1>GigaCorp Support</h1>
            <p>Knowledge Base Search</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="model-badge">Gemini 3.1 Flash Lite + FAISS</div>',
        unsafe_allow_html=True,
    )

    st.markdown('<hr class="sidebar-divider">', unsafe_allow_html=True)

    # Display status
    if _index_exists():
        st.markdown(
            '<div class="status-ok">Knowledge index is ready</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="status-warn">Knowledge index not found - rebuild below</div>',
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)

    if st.button("Clear Conversation", use_container_width=True):
        st.session_state.messages = []
        st.session_state.chat_display = []
        st.rerun()

    st.markdown("<br>", unsafe_allow_html=True)

    if st.button("Rebuild Index", use_container_width=True):
        with st.spinner("Rebuilding FAQ index..."):
            result = subprocess.run(
                [sys.executable, "-m", "vector_store.build_index"],
                capture_output=True,
                text=True,
                cwd=os.path.dirname(os.path.abspath(__file__)),
            )
        if result.returncode == 0:
            st.success("Index rebuilt successfully!")
            st.session_state.index_built = True
            st.rerun()
        else:
            st.error(f"Build failed:\n```\n{result.stderr[-800:]}\n```")

    st.markdown('<hr class="sidebar-divider">', unsafe_allow_html=True)

    with st.expander("About this assistant"):
        st.markdown(
            """
            This tool uses **Retrieval-Augmented Generation (RAG)**
            and conversational memory to answer support queries.

            **Workflow:**
            1. Search: The query is matched against GigaCorp's local FAISS vector store.
            2. Retrieve: Chunks from the FAQ are retrieved as context.
            3. Answer: Gemini 3.1 Flash Lite synthesises a response based on the context.
            4. History: Conversation memory allows natural follow-up questions.
            """
        )

# Main Workspace Header
st.markdown(
    """
    <div class="main-header">
        <h1>GigaCorp Support Desk</h1>
        <p>Ask questions about GigaCorp's policies, shipping, returns, and service tiers.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Render Welcome Panel when no chat history exists
if not st.session_state.chat_display:
    st.markdown(
        """
        <div class="welcome-card">
            <h3>Welcome! You can ask about:</h3>
            <ul>
                <li><strong>Shipping &amp; Delivery</strong> - timelines, rates, international shipping</li>
                <li><strong>Returns &amp; Refunds</strong> - return window, process steps, guidelines</li>
                <li><strong>Business Hours</strong> - support schedule, holidays, emergency lines</li>
                <li><strong>Service Tiers</strong> - plans, pricing, support response SLA agreements</li>
            </ul>
            <div class="tip">
                Tip: Ask follow-up questions naturally (e.g. "Do you ship to India?", followed by "How much does it cost?").
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# Render Chat History
for entry in st.session_state.chat_display:
    with st.chat_message(entry["role"]):
        st.markdown(entry["content"])

        if entry["role"] == "assistant" and entry.get("sources"):
            with st.expander("Sources", expanded=False):
                for i, src in enumerate(entry["sources"], start=1):
                    if isinstance(src, dict):
                        title = src.get("source", f"Document {i}")
                        snippet = src.get("content", "")
                    else:
                        title = str(src)
                        snippet = ""

                    snippet_html = f"<br><span style='color:#64748b;font-size:0.78rem;'>{snippet[:300]}...</span>" if snippet else ""
                    st.markdown(
                        f'<div class="source-citation">'
                        f'<strong>[{i}] {title}</strong>'
                        f"{snippet_html}"
                        f"</div>",
                        unsafe_allow_html=True,
                    )

# Input Box
user_input = st.chat_input("Ask a question...")

if user_input:
    # Display user bubble
    with st.chat_message("user"):
        st.markdown(user_input)

    st.session_state.messages.append(HumanMessage(content=user_input))
    st.session_state.chat_display.append(
        {"role": "user", "content": user_input, "sources": []}
    )

    # Process and display assistant bubble
    with st.chat_message("assistant"):
        with st.spinner("Searching..."):
            try:
                from backend.graph import run_query

                result = run_query(
                    st.session_state.graph,
                    user_input,
                    st.session_state.messages,
                )

                answer = result.get("answer", "No answer found.")
                sources = result.get("sources", [])

            except Exception as exc:
                answer = f"Error processing query: {exc}"
                sources = []

        st.markdown(answer)

        if sources:
            with st.expander("Sources", expanded=False):
                for i, src in enumerate(sources, start=1):
                    if isinstance(src, dict):
                        title = src.get("source", f"Document {i}")
                        snippet = src.get("content", "")
                    else:
                        title = str(src)
                        snippet = ""

                    snippet_html = f"<br><span style='color:#64748b;font-size:0.78rem;'>{snippet[:300]}...</span>" if snippet else ""
                    st.markdown(
                        f'<div class="source-citation">'
                        f'<strong>[{i}] {title}</strong>'
                        f"{snippet_html}"
                        f"</div>",
                        unsafe_allow_html=True,
                    )

    st.session_state.messages.append(AIMessage(content=answer))
    st.session_state.chat_display.append(
        {"role": "assistant", "content": answer, "sources": sources}
    )

    st.rerun()

