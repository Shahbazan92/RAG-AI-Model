import os
import hashlib
import tempfile

import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


# ---------------------------------------------------------------------
# Page configuration and visual theme
# ---------------------------------------------------------------------
st.set_page_config(
    page_title="Astra | AI Document Assistant",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

    :root {
        --bg: #080b14;
        --panel: #101624;
        --panel-2: #141d2e;
        --line: rgba(148, 163, 184, .16);
        --muted: #94a3b8;
        --text: #edf2ff;
        --textTxt: #94a3b8;
        --accent: #8b7cff;
        --accent-2: #42d6c5;
    }
    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }
    .stApp {
        background:
            radial-gradient(ellipse at 12% 0%, rgba(104, 84, 255, .16), transparent 32%),
            radial-gradient(ellipse at 88% 8%, rgba(48, 206, 190, .09), transparent 28%),
            var(--bg);
        color: var(--text);
    }
    [data-testid="stHeader"] { background: rgba(8, 11, 20, .72); }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0d1320 0%, #0a0f19 100%);
        border-right: 1px solid var(--line);
    }
    [data-testid="stSidebar"] > div:first-child { padding-top: 1.2rem; }
    .block-container { padding-top: 2.1rem; padding-bottom: 5rem; max-width: 1220px; }
    h1, h2, h3, .brand-title { font-family: 'Space Grotesk', sans-serif !important; }
    p, li, label, .stMarkdown { color: var(--textTxt); }
    .brand {
        display: flex; align-items: center; gap: 11px; margin: 0 0 26px 4px;
    }
    .brand-mark {
        width: 42px; height: 42px; border-radius: 14px;
        display: grid; place-items: center; color: white; font-size: 22px;
        background: linear-gradient(135deg, #8b7cff, #4b9bff 58%, #42d6c5);
        box-shadow: 0 8px 28px rgba(107, 91, 255, .28);
    }
    .brand-title { font-size: 19px; font-weight: 700; letter-spacing: -.5px; color: #f4f6ff; }
    .brand-sub { color: #8290a8; font-size: 11px; letter-spacing: 1.5px; text-transform: uppercase; }
    .eyebrow {
        color: #a99fff; text-transform: uppercase; letter-spacing: 2px;
        font-size: 11px; font-weight: 700; margin-bottom: 9px;
    }
    .hero-title {
        color: #f4f6ff; font-family: 'Space Grotesk', sans-serif;
        font-size: clamp(32px, 4vw, 48px); line-height: 1.08;
        font-weight: 700; letter-spacing: -1.8px; margin: 0;
    }
    .hero-gradient {
        background: linear-gradient(90deg, #b5aaff 0%, #83b8ff 48%, #68e5d4 100%);
        -webkit-background-clip: text; background-clip: text; color: transparent;
    }
    .hero-copy { color: #9aa8bf; font-size: 15px; line-height: 1.7; max-width: 690px; margin-top: 13px; }
    .glass-card {
        background: linear-gradient(145deg, rgba(22, 31, 49, .94), rgba(13, 19, 31, .94));
        border: 1px solid var(--line); border-radius: 18px;
        padding: 18px 19px; min-height: 112px;
        box-shadow: 0 12px 36px rgba(0,0,0,.13);
    }
    .stat-label { color: #8d9bb2; font-size: 12px; margin-bottom: 9px; }
    .stat-value { color: #f2f5ff; font-family: 'Space Grotesk', sans-serif; font-size: 25px; font-weight: 700; }
    .stat-note { color: #71819b; font-size: 11px; margin-top: 4px; }
    .section-label {
        color: #e9edfa; font-family: 'Space Grotesk', sans-serif;
        font-size: 16px; font-weight: 600; margin: 22px 0 10px;
    }
    .hint-card {
        background: rgba(18, 27, 43, .76); border: 1px solid var(--line);
        border-radius: 14px; padding: 14px 16px; color: #aab6ca;
        font-size: 13px; line-height: 1.55; min-height: 88px;
    }
    .hint-card b { color: #e8ecfb; display: block; margin-bottom: 5px; }
    .status-pill {
        display: inline-flex; align-items: center; gap: 7px; border-radius: 999px;
        border: 1px solid rgba(66,214,197,.25); color: #7de6d8;
        background: rgba(66,214,197,.08); padding: 6px 10px; font-size: 11px; font-weight: 700;
    }
    .muted { color: #8b99b0; font-size: 12px; }
    .stButton > button {
        border-radius: 11px; border: 1px solid rgba(139,124,255,.38);
        background: linear-gradient(100deg, #7566ed, #5c83ed);
        color: white; font-weight: 700; min-height: 42px;
        transition: all .18s ease;
    }
    .stButton > button:hover {
        border-color: #a99fff; color: white;
        box-shadow: 0 7px 22px rgba(117,102,237,.25);
        transform: translateY(-1px);
    }
    [data-testid="stFileUploader"] {
        background: rgba(17, 25, 40, .72); border: 1px dashed rgba(139,124,255,.48);
        border-radius: 15px; padding: 10px;
    }
    [data-testid="stFileUploader"] section { border: 0; }
    [data-testid="stChatMessage"] {
        background: rgba(17, 25, 40, .72); border: 1px solid var(--line);
        border-radius: 16px; padding: 14px 17px; margin-bottom: 12px;
    }
    /* High-contrast composer and text fields: light input surface + dark text */
    .stTextInput input,
    .stTextArea textarea,
    [data-testid="stChatInput"],
    [data-testid="stChatInput"] > div,
    [data-testid="stChatInput"] [data-baseweb="textarea"],
    [data-testid="stChatInput"] textarea {
        background: #f8fafc !important;
        color: #172033 !important;
        border: 1px solid #b8c7d9 !important;
        border-radius: 15px !important;
        caret-color: #4f46e5 !important;
        -webkit-text-fill-color: #172033 !important;
        opacity: 1 !important;
    }
    [data-testid="stChatInput"] textarea {
        background: transparent !important;
        border: none !important;
        box-shadow: none !important;
    }
    .stTextInput input::placeholder,
    .stTextArea textarea::placeholder,
    [data-testid="stChatInput"] textarea::placeholder {
        color: #64748b !important;
        -webkit-text-fill-color: #64748b !important;
        opacity: 1 !important;
    }
    [data-testid="stChatInput"]:focus-within,
    [data-testid="stChatInput"] [data-baseweb="textarea"]:focus-within {
        border-color: #7566ed !important;
        box-shadow: 0 0 0 2px rgba(117,102,237,.16) !important;
    }
    [data-testid="stChatInput"] button {
        color: #5145b8 !important;
        background: transparent !important;
    }
    [data-testid="stExpander"] {
        background: rgba(15, 23, 37, .72); border: 1px solid var(--line);
        border-radius: 13px;
    }
    .stAlert { border-radius: 13px; }
    hr { border-color: var(--line); }
    footer { visibility: hidden; }
    #MainMenu { visibility: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------
# API key: Streamlit Cloud Secrets first; environment variable fallback
# No key entry is shown to public app users.
# ---------------------------------------------------------------------
try:
    groq_api_key = st.secrets.get("GROQ_API_KEY", "")
except Exception:
    groq_api_key = ""

groq_api_key = groq_api_key or os.getenv("GROQ_API_KEY", "")


# ---------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------
defaults = {
    "messages": [],
    "vectorstore": None,
    "indexed_pdf_hash": None,
    "document_name": None,
    "chunk_count": 0,
    "page_count": 0,
}
for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ---------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        """
        <div class="brand">
            <div class="brand-mark">✦</div>
            <div>
                <div class="brand-title">Astra</div>
                <div class="brand-sub">AI Document Assistant</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("#### Workspace")
    st.caption("Upload a PDF and start asking questions about its content.")
    uploaded_file = st.file_uploader(
        "Add a document",
        type=["pdf"],
        help="Choose a PDF document to index and chat with.",
        key="pdf_uploader",
    )

    st.markdown("---")
    st.markdown("#### Document status")
    if st.session_state.indexed_pdf_hash:
        st.markdown('<span class="status-pill">● DOCUMENT INDEXED</span>', unsafe_allow_html=True)
        st.markdown(f"**{st.session_state.document_name or 'Uploaded PDF'}**")
        st.caption(
            f"{st.session_state.page_count} pages · "
            f"{st.session_state.chunk_count} text chunks"
        )
    else:
        st.markdown('<span class="muted">No document loaded yet</span>', unsafe_allow_html=True)
        st.caption("Your document status will appear here after indexing.")

    st.markdown("---")
    if st.button("＋  New conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.markdown(
        """
        <div style="margin-top:22px; padding:14px; border-radius:14px;
                    background:rgba(139,124,255,.08); border:1px solid rgba(139,124,255,.18);">
          <div style="font-size:11px; color:#b8adff; font-weight:700; letter-spacing:1px;">POWERED BY</div>
          <div style="color:#dce4f5; font-size:12px; line-height:1.9; margin-top:7px;">
            Groq · LangChain<br>
            Hugging Face · ChromaDB
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------
# Main hero
# ---------------------------------------------------------------------
st.markdown('<div class="eyebrow">✦ YOUR KNOWLEDGE, CONVERSATIONAL</div>', unsafe_allow_html=True)
st.markdown(
    '<h1 class="hero-title">Chat with your <span class="hero-gradient">documents.</span></h1>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="hero-copy">Turn lengthy PDFs into clear answers. Upload a document, ask questions '
    'in natural language, and explore the source passages behind every response.</div>',
    unsafe_allow_html=True,
)

st.markdown("<br>", unsafe_allow_html=True)


# ---------------------------------------------------------------------
# API configuration notice
# ---------------------------------------------------------------------
if not groq_api_key:
    st.error(
        "Groq API key is not configured. Add GROQ_API_KEY to your "
        "Streamlit Cloud app's Settings → Secrets, then restart the app."
    )


# ---------------------------------------------------------------------
# PDF ingestion — same loader, splitter, embedding model and Chroma flow
# ---------------------------------------------------------------------
if uploaded_file is not None:
    pdf_bytes = uploaded_file.getvalue()
    pdf_hash = hashlib.sha256(pdf_bytes).hexdigest()

    if st.session_state.indexed_pdf_hash != pdf_hash:
        with st.spinner("Preparing your document · extracting text and building the search index..."):
            temp_path = None
            try:
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
                    temp_file.write(pdf_bytes)
                    temp_path = temp_file.name

                documents = PyPDFLoader(temp_path).load()
                splitter = RecursiveCharacterTextSplitter(
                    chunk_size=1000,
                    chunk_overlap=200,
                )
                chunks = splitter.split_documents(documents)

                if not chunks:
                    st.error("No readable text was found in this PDF. Please try another document.")
                    st.stop()

                embeddings = HuggingFaceEmbeddings(
                    model_name="sentence-transformers/all-MiniLM-L6-v2",
                    model_kwargs={"device": "cpu"},
                    encode_kwargs={"normalize_embeddings": True},
                )

                st.session_state.vectorstore = Chroma.from_documents(
                    documents=chunks,
                    embedding=embeddings,
                    collection_name="handbook_collection",
                )
                st.session_state.indexed_pdf_hash = pdf_hash
                st.session_state.document_name = uploaded_file.name
                st.session_state.chunk_count = len(chunks)
                st.session_state.page_count = len(documents)
                st.session_state.messages = []

                st.success(
                    f"Your document is ready — {len(documents)} pages indexed "
                    f"into {len(chunks)} searchable chunks."
                )

            except Exception as exc:
                st.error(f"PDF indexing failed: {type(exc).__name__}: {exc}")
                st.stop()
            finally:
                if temp_path and os.path.exists(temp_path):
                    os.remove(temp_path)


# ---------------------------------------------------------------------
# Dashboard cards
# ---------------------------------------------------------------------
col_a, col_b, col_c = st.columns(3)
with col_a:
    st.markdown(
        f'<div class="glass-card"><div class="stat-label">DOCUMENT</div>'
        f'<div class="stat-value" style="font-size:19px;">'
        f'{st.session_state.document_name or "Not uploaded"}</div>'
        f'<div class="stat-note">Current workspace file</div></div>',
        unsafe_allow_html=True,
    )
with col_b:
    st.markdown(
        f'<div class="glass-card"><div class="stat-label">PAGES PROCESSED</div>'
        f'<div class="stat-value">{st.session_state.page_count}</div>'
        f'<div class="stat-note">PDF pages extracted</div></div>',
        unsafe_allow_html=True,
    )
with col_c:
    st.markdown(
        f'<div class="glass-card"><div class="stat-label">SEARCHABLE CHUNKS</div>'
        f'<div class="stat-value">{st.session_state.chunk_count}</div>'
        f'<div class="stat-note">Semantic retrieval index</div></div>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------
# Welcome panel / suggested prompts
# ---------------------------------------------------------------------
if st.session_state.vectorstore is None:
    st.markdown('<div class="section-label">Get started</div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            '<div class="hint-card"><b>01 · Upload a PDF</b>'
            'Choose a document from the workspace panel on the left.</div>',
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            '<div class="hint-card"><b>02 · Let AI read it</b>'
            'The app extracts text, creates embeddings, and builds a searchable index.</div>',
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            '<div class="hint-card"><b>03 · Ask naturally</b>'
            'Ask questions and get answers grounded in your uploaded document.</div>',
            unsafe_allow_html=True,
        )
    st.info("Upload a PDF from the left sidebar to activate your document chat.")
else:
    st.markdown('<div class="section-label">Conversation</div>', unsafe_allow_html=True)

    # Replay conversation and source references on every Streamlit rerun.
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant" and message.get("sources"):
                with st.expander("▤  View supporting source passages"):
                    for source_index, source in enumerate(message["sources"], start=1):
                        st.markdown(
                            f"**Source {source_index} · Page {source['page']}**"
                        )
                        st.caption(source["file"])
                        st.write(source["text"])
                        if source_index < len(message["sources"]):
                            st.divider()

    # Suggested question chips as simple clickable buttons.
    if not st.session_state.messages:
        st.markdown(
            '<div class="muted" style="margin:4px 0 12px;">Not sure where to begin? Try a question like these.</div>',
            unsafe_allow_html=True,
        )
        q1, q2, q3 = st.columns(3)
        suggestions = [
            "Summarize this document",
            "What are the main topics?",
            "List the key findings",
        ]
        chosen_question = None
        with q1:
            if st.button("✧  Summarize document", use_container_width=True):
                chosen_question = suggestions[0]
        with q2:
            if st.button("⌕  Main topics", use_container_width=True):
                chosen_question = suggestions[1]
        with q3:
            if st.button("▤  Key findings", use_container_width=True):
                chosen_question = suggestions[2]
    else:
        chosen_question = None

    user_query = st.chat_input("Ask anything about your document...")

    if chosen_question and not user_query:
        user_query = chosen_question

    if user_query:
        st.session_state.messages.append({"role": "user", "content": user_query})
        with st.chat_message("user"):
            st.markdown(user_query)

        with st.chat_message("assistant"):
            with st.spinner("Searching your document and composing an answer..."):
                try:
                    if not groq_api_key:
                        raise ValueError("GROQ_API_KEY is missing from Streamlit Secrets.")

                    results = st.session_state.vectorstore.similarity_search(
                        user_query,
                        k=5,
                    )

                    if not results:
                        answer = "I could not find relevant information in the uploaded document."
                        source_payload = []
                    else:
                        context_str = "\n\n".join(
                            doc.page_content for doc in results
                        )

                        llm = ChatGroq(
                            model="openai/gpt-oss-120b",
                            temperature=0,
                            api_key=groq_api_key,
                            max_retries=2,
                        )

                        prompt = ChatPromptTemplate.from_messages([
                            (
                                "system",
                                "You are a helpful AI document assistant. Answer using ONLY the provided context. "
                                "If the answer is not available in the context, say that the uploaded "
                                "document does not contain sufficient information. Do not invent information. "
                                "Be clear, structured, and concise."
                            ),
                            (
                                "human",
                                "Context:\n{context}\n\nQuestion:\n{question}\n\nAnswer:"
                            ),
                        ])

                        chain = prompt | llm | StrOutputParser()
                        answer = chain.invoke({
                            "context": context_str,
                            "question": user_query,
                        })

                        source_payload = [
                            {
                                "page": doc.metadata.get("page", 0) + 1,
                                "file": os.path.basename(
                                    doc.metadata.get("source", st.session_state.document_name or "PDF document")
                                ),
                                "text": doc.page_content[:700],
                            }
                            for doc in results
                        ]

                    st.markdown(answer)
                    if source_payload:
                        with st.expander("▤  View supporting source passages"):
                            for source_index, source in enumerate(source_payload, start=1):
                                st.markdown(
                                    f"**Source {source_index} · Page {source['page']}**"
                                )
                                st.caption(source["file"])
                                st.write(source["text"])
                                if source_index < len(source_payload):
                                    st.divider()

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": source_payload,
                    })

                except Exception as exc:
                    print(f"Groq RAG Error: {type(exc).__name__}: {exc}")
                    friendly_error = (
                        "I couldn't generate an answer this time. Please check the app logs "
                        "or verify that the Groq API key is configured correctly."
                    )
                    st.error(friendly_error)
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": friendly_error,
                    })

st.markdown("---")
st.markdown(
    '<div style="text-align:center; color:#68778f; font-size:11px; letter-spacing:.4px;">'
    'ASTRA AI DOCUMENT ASSISTANT · BUILT WITH PYTHON, LANGCHAIN, GROQ & CHROMADB'
    '</div>',
    unsafe_allow_html=True,
)
