"""
GigaCorp Customer Support Desk - Web Interface
"""

import os
import sys
import subprocess

import streamlit as st
from langchain_core.messages import HumanMessage, AIMessage

# Configure Streamlit page parameters
st.set_page_config(
    page_title="GigaCorp Customer Support",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom premium stylesheet for a professional SaaS support desk look
CSS_STYLING = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    background-color: #0b0f19;
    color: #f8fafc;
}

.stApp {
    background-color: #0b0f19;
}

/* Sidebar Styling */
[data-testid="stSidebar"] {
    background-color: #0e1326;
    border-right: 1px solid #1f293d;
}
[data-testid="stSidebar"] * {
    color: #cbd5e1 !important;
}

.sidebar-title {
    font-size: 1.25rem;
    font-weight: 700;
    color: #ffffff !important;
    margin-bottom: 4px;
}

.sidebar-subtitle {
    font-size: 0.78rem;
    color: #64748b !important;
    margin-bottom: 16px;
}

.sidebar-divider {
    border: none;
    border-top: 1px solid #1f293d;
    margin: 20px 0;
}

/* Status Cards */
.status-pill {
    font-size: 0.75rem;
    font-weight: 600;
    padding: 6px 12px;
    border-radius: 4px;
    text-align: center;
    margin-bottom: 12px;
    display: inline-block;
}
.status-pill.ready {
    background-color: rgba(16, 185, 129, 0.1);
    color: #10b981 !important;
    border: 1px solid rgba(16, 185, 129, 0.2);
}
.status-pill.missing {
    background-color: rgba(239, 68, 68, 0.1);
    color: #ef4444 !important;
    border: 1px solid rgba(239, 68, 68, 0.2);
}

.model-badge {
    font-size: 0.72rem;
    color: #94a3b8 !important;
    background-color: #161f38;
    border: 1px solid #23355c;
    padding: 4px 8px;
    border-radius: 4px;
    display: inline-block;
    margin-bottom: 16px;
}

/* App Main Headers */
.desk-header {
    border-bottom: 1px solid #1f293d;
    padding-bottom: 16px;
    margin-bottom: 24px;
}
.desk-header h1 {
    font-size: 1.75rem;
    font-weight: 700;
    letter-spacing: -0.5px;
    margin: 0 0 6px 0;
    color: #ffffff !important;
}
.desk-header p {
    font-size: 0.9rem;
    color: #64748b !important;
    margin: 0;
}

/* Dashboard Cards */
.info-card {
    background-color: #111827;
    border: 1px solid #1f293d;
    border-radius: 8px;
    padding: 20px;
    margin-bottom: 16px;
}
.info-card h4 {
    font-size: 0.95rem;
    font-weight: 600;
    color: #3b82f6 !important;
    margin: 0 0 10px 0;
}
.info-card ul {
    list-style-type: none;
    padding-left: 0;
    margin: 0;
}
.info-card ul li {
    font-size: 0.85rem;
    color: #94a3b8;
    margin-bottom: 8px;
    padding-left: 14px;
    position: relative;
}
.info-card ul li::before {
    content: "•";
    color: #3b82f6;
    font-weight: bold;
    position: absolute;
    left: 0;
}

/* Custom Citation Block */
.citation-block {
    background-color: #0c101d;
    border: 1px solid #1f293d;
    border-left: 3px solid #3b82f6;
    border-radius: 4px;
    padding: 12px;
    margin: 8px 0;
}
.citation-block-title {
    font-size: 0.8rem;
    font-weight: 600;
    color: #3b82f6 !important;
    margin-bottom: 4px;
}
.citation-block-text {
    font-size: 0.78rem;
    color: #64748b !important;
    line-height: 1.4;
}

/* Chat Bubbles custom borders */
[data-testid="stChatMessage"] {
    border-bottom: 1px solid #0f172a !important;
    padding: 16px 8px !important;
}

/* Buttons styling */
.stButton > button {
    background-color: #111827 !important;
    border: 1px solid #1f293d !important;
    border-radius: 6px !important;
    color: #cbd5e1 !important;
    font-size: 0.85rem !important;
    font-weight: 500 !important;
}
.stButton > button:hover {
    border-color: #3b82f6 !important;
    color: #ffffff !important;
    background-color: #172554 !important;
}

/* Input Fields styling */
[data-testid="stChatInput"] textarea {
    background-color: #0f172a !important;
    border: 1px solid #1f293d !important;
    border-radius: 6px !important;
    color: #f8fafc !important;
}
[data-testid="stChatInput"] textarea:focus {
    border-color: #3b82f6 !important;
}

/* Scrollbars */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: #0b0f19; }
::-webkit-scrollbar-thumb { background: #1f293d; border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: #3b82f6; }
</style>
"""

st.markdown(CSS_STYLING, unsafe_allow_html=True)


@st.cache_resource(show_spinner="Initializing knowledge graph...")
def _load_graph():
    from backend.graph import build_graph
    return build_graph()


def _index_exists() -> bool:
    index_dir = os.path.join(os.path.dirname(__file__), "vector_store", "faiss_index")
    return os.path.isdir(index_dir) and bool(os.listdir(index_dir))


# Initialize conversational states
if "messages" not in st.session_state:
    st.session_state.messages = []

if "chat_display" not in st.session_state:
    st.session_state.chat_display = []

if "graph" not in st.session_state:
    st.session_state.graph = _load_graph()

if "index_built" not in st.session_state:
    st.session_state.index_built = _index_exists()

# Sidebar Controls
with st.sidebar:
    st.markdown('<div class="sidebar-title">GigaCorp Admin</div>', unsafe_allow_html=True)
    st.markdown('<div class="sidebar-subtitle">Support System Controls</div>', unsafe_allow_html=True)

    if _index_exists():
        st.markdown('<div class="status-pill ready">FAISS Database: Connected</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="status-pill missing">FAISS Database: Missing</div>', unsafe_allow_html=True)

    st.markdown('<div class="model-badge">Engine: Gemini 3.1 Flash Lite</div>', unsafe_allow_html=True)

    st.markdown('<hr class="sidebar-divider">', unsafe_allow_html=True)

    # Document Uploader
    st.markdown('<div class="sidebar-subtitle">Upload Document (.txt, .pdf)</div>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader(
        "Upload document",
        type=["pdf", "txt"],
        label_visibility="collapsed"
    )
    
    if uploaded_file is not None:
        data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
        os.makedirs(data_dir, exist_ok=True)
        dest_path = os.path.join(data_dir, uploaded_file.name)
        
        with open(dest_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
            
        st.info("Document saved. Click 'Rebuild Search Index' below to merge it into the database.")
    
    st.markdown(
        "<div style='font-size:0.75rem;color:#64748b;margin-top:-8px;line-height:1.3;'>"
        "Uploads will be processed alongside the default GigaCorp FAQ."
        "</div>",
        unsafe_allow_html=True
    )

    st.markdown('<hr class="sidebar-divider">', unsafe_allow_html=True)

    # Sidebar Actions
    if st.button("Clear History", use_container_width=True):
        st.session_state.messages = []
        st.session_state.chat_display = []
        st.rerun()

    st.markdown("<br>", unsafe_allow_html=True)

    if st.button("Rebuild Search Index", use_container_width=True):
        with st.spinner("Re-indexing FAQs..."):
            result = subprocess.run(
                [sys.executable, "-m", "vector_store.build_index"],
                capture_output=True,
                text=True,
                cwd=os.path.dirname(os.path.abspath(__file__)),
            )
        if result.returncode == 0:
            st.success("Search index rebuilt!")
            st.session_state.index_built = True
            st.rerun()
        else:
            st.error(f"Build failed:\n```\n{result.stderr[-800:]}\n```")

    st.markdown('<hr class="sidebar-divider">', unsafe_allow_html=True)

    with st.expander("System Specs"):
        st.markdown(
            """
            - **Retrieval**: FAISS Index
            - **Chunking**: Character-recursive (size: 1000)
            - **Model**: gemini-3.1-flash-lite
            - **Embeddings**: gemini-embedding-2
            - **Memory**: Context-condensing StateGraph
            """
        )

# Main Support Desk UI
st.markdown(
    """
    <div class="desk-header">
        <h1>GigaCorp Support Desk</h1>
        <p>Internal customer assistance portal. Powered by live retrieval from GigaCorp policy guides.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Dashboard Suggestion Panel (displayed if chat is empty)
if not st.session_state.chat_display:
    st.markdown("### Support Directory")
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown(
            """
            <div class="info-card">
                <h4>Shipping & Logistics</h4>
                <ul>
                    <li>Domestic US shipping tiers</li>
                    <li>International shipping rules & duties</li>
                    <li>Timeline & rates for India</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col2:
        st.markdown(
            """
            <div class="info-card">
                <h4>Returns & Billing</h4>
                <ul>
                    <li>30-day return criteria</li>
                    <li>Refund processing timelines</li>
                    <li>Supported payments & billing</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col3:
        st.markdown(
            """
            <div class="info-card">
                <h4>Operational Support</h4>
                <ul>
                    <li>Business hours & holidays</li>
                    <li>Service tiers (Basic/Pro/Enterprise)</li>
                    <li>Technical troubleshooting escalation</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with st.expander("About this assistant"):
        st.markdown(
            """
            This tool uses **Retrieval-Augmented Generation (RAG)**
            and conversational memory to answer support queries.

            **Workflow:**
            1. Search: The query is matched against GigaCorp's local FAISS vector store containing default FAQ sheets and any uploaded documents.
            2. Retrieve: Chunks from the parsed files are retrieved as context.
            3. Answer: Gemini 3.1 Flash Lite synthesises a response based on the context.
            4. History: Conversation memory allows natural follow-up questions.
            """
        )

    # Clickable Suggested Queries to assist testing
    st.markdown("<br><strong>Quick Test Queries:</strong>", unsafe_allow_html=True)
    q_col1, q_col2, q_col3 = st.columns(3)
    
    selected_query = None
    with q_col1:
        if st.button("Do you ship to India?", use_container_width=True):
            selected_query = "Do you ship to India?"
    with q_col2:
        if st.button("What is the return window?", use_container_width=True):
            selected_query = "What is the return window?"
    with q_col3:
        if st.button("What are your business hours?", use_container_width=True):
            selected_query = "What are your business hours?"

    if selected_query:
        # Pre-fill query workflow
        st.session_state.messages.append(HumanMessage(content=selected_query))
        st.session_state.chat_display.append(
            {"role": "user", "content": selected_query, "sources": []}
        )
        
        # Immediate query resolution
        from backend.graph import run_query
        with st.spinner("Processing query..."):
            result = run_query(
                st.session_state.graph,
                selected_query,
                st.session_state.messages
            )
        
        answer = result.get("answer", "No answer found.")
        sources = result.get("sources", [])
        
        st.session_state.messages.append(AIMessage(content=answer))
        st.session_state.chat_display.append(
            {"role": "assistant", "content": answer, "sources": sources}
        )
        st.rerun()

# Render Conversational Turn Outputs
for entry in st.session_state.chat_display:
    with st.chat_message(entry["role"]):
        st.markdown(entry["content"])

        if entry["role"] == "assistant" and entry.get("sources"):
            with st.expander("Reference Sources", expanded=False):
                for i, src in enumerate(entry["sources"], start=1):
                    if isinstance(src, dict):
                        title = src.get("source", f"Document {i}")
                        snippet = src.get("content", "")
                    else:
                        title = str(src)
                        snippet = ""

                    snippet_html = f"<div class='citation-block-text'>{snippet[:300]}...</div>" if snippet else ""
                    st.markdown(
                        f'<div class="citation-block">'
                        f'<div class="citation-block-title">[{i}] {title}</div>'
                        f"{snippet_html}"
                        f"</div>",
                        unsafe_allow_html=True,
                    )

# Standard Query Input
user_input = st.chat_input("Enter your question here...")

if user_input:
    # Immediately render input
    with st.chat_message("user"):
        st.markdown(user_input)

    st.session_state.messages.append(HumanMessage(content=user_input))
    st.session_state.chat_display.append(
        {"role": "user", "content": user_input, "sources": []}
    )

    # Call graph pipeline
    with st.chat_message("assistant"):
        with st.spinner("Resolving query..."):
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
            with st.expander("Reference Sources", expanded=False):
                for i, src in enumerate(sources, start=1):
                    if isinstance(src, dict):
                        title = src.get("source", f"Document {i}")
                        snippet = src.get("content", "")
                    else:
                        title = str(src)
                        snippet = ""

                    snippet_html = f"<div class='citation-block-text'>{snippet[:300]}...</div>" if snippet else ""
                    st.markdown(
                        f'<div class="citation-block">'
                        f'<div class="citation-block-title">[{i}] {title}</div>'
                        f"{snippet_html}"
                        f"</div>",
                        unsafe_allow_html=True,
                    )

    st.session_state.messages.append(AIMessage(content=answer))
    st.session_state.chat_display.append(
        {"role": "assistant", "content": answer, "sources": sources}
    )

    st.rerun()


