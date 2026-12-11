import os
import hashlib
import shutil
import tempfile
from pathlib import Path

import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


# -------------------------------------------------------------------
# Page configuration
# -------------------------------------------------------------------
st.set_page_config(
    page_title="Astra | AI Document Assistant",
    page_icon="📘",
    layout="wide",
    initial_sidebar_state="expanded",
)

DB_DIR = "./chroma_db_app"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
COLLECTION_NAME = "handbook_collection"


# -------------------------------------------------------------------
# Premium dark UI
# NOTE: Streamlit's parameter is unsafe_allow_html (not
# unsafe_allowed_html). This fixes the error in the original file.
# -------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

    :root {
        --bg: #080d18;
        --panel: #101a2b;
        --panel-2: #142238;
        --line: rgba(148, 163, 184, .16);
        --muted: #9aabc2;
        --text: #edf4ff;
        --blue: #5b9cff;
        --cyan: #55d6e8;
    }

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }

    .stApp {
        background:
            radial-gradient(circle at 12% 0%, rgba(42, 103, 190, .20), transparent 32%),
            radial-gradient(circle at 92% 8%, rgba(27, 176, 190, .11), transparent 28%),
            var(--bg);
        color: var(--text);
    }

    [data-testid="stHeader"] {
        background: rgba(8, 13, 24, .72);
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0d1728 0%, #0a1220 100%);
        border-right: 1px solid var(--line);
    }

    [data-testid="stSidebar"] * {
        color: #e8f0fc;
    }

    .block-container {
        max-width: 1440px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    h1, h2, h3, h4 {
        font-family: 'Space Grotesk', sans-serif !important;
        color: #f4f8ff !important;
        letter-spacing: -.025em;
    }

    p, label, .stMarkdown, [data-testid="stCaptionContainer"] {
        color: #c5d2e4;
    }

    .hero {
        position: relative;
        overflow: hidden;
        padding: 34px 38px;
        margin: 4px 0 26px 0;
        border: 1px solid rgba(116, 169, 255, .25);
        border-radius: 24px;
        background: linear-gradient(115deg, rgba(23, 53, 96, .96), rgba(16, 39, 66, .94) 58%, rgba(13, 74, 91, .88));
        box-shadow: 0 18px 55px rgba(0, 0, 0, .24);
    }

    .hero:after {
        content: "";
        position: absolute;
        width: 260px;
        height: 260px;
        right: -70px;
        top: -125px;
        border-radius: 50%;
        border: 1px solid rgba(151, 205, 255, .24);
        box-shadow: 0 0 0 28px rgba(151, 205, 255, .035), 0 0 0 58px rgba(151, 205, 255, .025);
    }

    .eyebrow {
        color: #8edcf0;
        font-size: .76rem;
        font-weight: 700;
        letter-spacing: .16em;
        text-transform: uppercase;
        margin-bottom: 10px;
    }

    .hero h1 {
        font-size: clamp(2rem, 4vw, 3rem);
        line-height: 1.12;
        margin: 0 0 12px 0;
        color: #ffffff !important;
    }

    .hero p {
        max-width: 720px;
        color: #c7d8ee;
        font-size: 1.02rem;
        margin: 0;
        line-height: 1.65;
    }

    .section-kicker {
        color: #7eb6ff;
        font-size: .76rem;
        font-weight: 700;
        letter-spacing: .13em;
        text-transform: uppercase;
        margin: 8px 0 7px;
    }

    .panel {
        background: linear-gradient(145deg, rgba(20, 34, 56, .94), rgba(13, 24, 41, .96));
        border: 1px solid var(--line);
        border-radius: 18px;
        padding: 20px 22px;
        box-shadow: 0 12px 35px rgba(0, 0, 0, .14);
    }

    .metric {
        background: linear-gradient(145deg, #152943, #101c30);
        border: 1px solid rgba(125, 170, 230, .18);
        border-radius: 17px;
        padding: 17px 19px;
        min-height: 112px;
    }

    .metric-label {
        color: #9fb2cb;
        font-size: .82rem;
        font-weight: 600;
        margin-bottom: 9px;
    }

    .metric-value {
        color: #f4f8ff;
        font-family: 'Space Grotesk', sans-serif;
        font-size: 1.8rem;
        font-weight: 700;
        line-height: 1.1;
    }

    .metric-note {
        color: #7fa4d0;
        font-size: .75rem;
        margin-top: 7px;
    }

    .upload-hint {
        background: rgba(39, 90, 150, .13);
        border: 1px dashed rgba(104, 165, 255, .45);
        border-radius: 16px;
        padding: 15px 18px;
        color: #c6d8ef;
        margin-bottom: 12px;
    }

    [data-testid="stFileUploader"] {
        background: rgba(17, 31, 51, .7);
        border: 1px solid var(--line);
        border-radius: 16px;
        padding: 12px;
    }

    [data-testid="stFileUploader"] section {
        background: transparent;
    }

    [data-testid="stFileUploader"] button {
        background: #1d3c63 !important;
        color: #ffffff !important;
        border: 1px solid #477ab7 !important;
        border-radius: 10px !important;
    }

    .stButton > button {
        width: 100%;
        min-height: 44px;
        color: #ffffff !important;
        font-weight: 700;
        border: 1px solid rgba(121, 180, 255, .42);
        border-radius: 11px;
        background: linear-gradient(100deg, #3479dc, #2462b8);
        transition: all .2s ease;
    }

    .stButton > button:hover {
        border-color: #8cc6ff;
        background: linear-gradient(100deg, #438cf0, #2c73cf);
        box-shadow: 0 8px 22px rgba(39, 112, 210, .25);
        transform: translateY(-1px);
    }

    /* High-contrast input fields: dark text on a light surface */
    .stTextInput input,
    .stTextArea textarea,
    [data-testid="stChatInput"] textarea,
    [data-testid="stChatInput"] input {
        color: #172033 !important;
        -webkit-text-fill-color: #172033 !important;
        background: #f8fafc !important;
        border: 1px solid #cbd5e1 !important;
        border-radius: 12px !important;
        caret-color: #2563eb !important;
    }

    .stTextInput input::placeholder,
    .stTextArea textarea::placeholder,
    [data-testid="stChatInput"] textarea::placeholder {
        color: #64748b !important;
        -webkit-text-fill-color: #64748b !important;
        opacity: 1 !important;
    }

    [data-testid="stChatInput"] {
        background: #f8fafc !important;
        border: 1px solid #cbd5e1 !important;
        border-radius: 16px !important;
    }

    [data-testid="stChatInput"] textarea {
        background: #f8fafc !important;
        color: #172033 !important;
        -webkit-text-fill-color: #172033 !important;
        border: none !important;
    }

    [data-testid="stChatInput"] button {
        color: #ffffff !important;
    }

    [data-testid="stChatMessage"] {
        background: rgba(18, 32, 52, .78);
        border: 1px solid rgba(139, 169, 207, .13);
        border-radius: 16px;
        padding: 12px 15px;
        margin-bottom: 12px;
    }

    [data-testid="stExpander"] {
        background: rgba(17, 31, 51, .65);
        border: 1px solid var(--line);
        border-radius: 13px;
    }

    [data-testid="stAlert"] {
        border-radius: 13px;
    }

    hr {
        border-color: rgba(148, 163, 184, .14);
    }

    .sidebar-brand {
        padding: 8px 0 18px;
    }

    .sidebar-brand .brand-icon {
        font-size: 2rem;
    }

    .sidebar-brand .brand-name {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 1.25rem;
        font-weight: 700;
        color: #ffffff;
    }

    .sidebar-brand .brand-sub {
        color: #8fa6c4;
        font-size: .78rem;
        margin-top: 2px;
    }

    .sidebar-step {
        color: #c1d0e4;
        font-size: .87rem;
        line-height: 1.55;
        margin: 7px 0;
    }

    .status-pill {
        display: inline-block;
        padding: 5px 10px;
        border-radius: 999px;
        background: rgba(47, 185, 148, .12);
        border: 1px solid rgba(47, 185, 148, .3);
        color: #75e0bd;
        font-size: .75rem;
        font-weight: 700;
    }

    @media (max-width: 768px) {
        .block-container { padding: 1rem 1rem 2rem; }
        .hero { padding: 25px 22px; border-radius: 18px; }
        .hero p { font-size: .93rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# -------------------------------------------------------------------
# Session state
# -------------------------------------------------------------------
for key, default in {
    "messages": [],
    "indexed": False,
    "file_hash": None,
    "vectorstore": None,
    "total_pages": 0,
    "total_chunks": 0,
    "file_name": None,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default


# -------------------------------------------------------------------
# Sidebar
# -------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-brand">
            <div class="brand-icon">📘</div>
            <div class="brand-name"><b>Astra</b> AI Document Assistant</div>
            <div class="brand-sub">Your intelligent PDF knowledge assistant</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("---")
    st.markdown("### 🔐 API configuration")

    # Configure this in Streamlit Cloud:
    # App -> Settings -> Secrets
    # GROQ_API_KEY = "your_actual_groq_api_key"
    try:
        groq_api_key = st.secrets["GROQ_API_KEY"]
    except (KeyError, FileNotFoundError):
        groq_api_key = os.environ.get("GROQ_API_KEY", "")

    if groq_api_key:
        os.environ["GROQ_API_KEY"] = groq_api_key
        st.markdown(
            '<span class="status-pill">● Groq API connected through Secrets</span>',
            unsafe_allow_html=True,
        )
    else:
        st.error(
            "GROQ_API_KEY is not configured. Add it in Streamlit Cloud "
            "under App → Settings → Secrets."
        )

    st.markdown("---")
    st.markdown("### 🚀 How to use")
    st.markdown(
        """
        <div class="sidebar-step"> <b>01</b> &nbsp; API key loads securely from Streamlit Secrets.</div>
        <div class="sidebar-step"> <b>02</b> &nbsp; Upload a PDF document.</div>
        <div class="sidebar-step"> <b>03</b> &nbsp; Wait for document indexing.</div>
        <div class="sidebar-step"> <b>04</b> &nbsp; Ask questions in natural language.</div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("---")
    st.caption("Powered by Groq · LangChain · Hugging Face · ChromaDB")


# -------------------------------------------------------------------
# Hero header
# -------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
        <div class="eyebrow">AI-powered document intelligence</div>
        <h1>Chat with your documents.</h1>
        <p>Turn lengthy PDFs into clear answers. Upload a document, ask questions,
        and explore context-aware responses grounded in your own content.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# -------------------------------------------------------------------
# Upload and document indexing
# -------------------------------------------------------------------
left_col, right_col = st.columns([1.65, 1], gap="large")

with left_col:
    st.markdown('<div class="section-kicker">01 / Your knowledge source</div>', unsafe_allow_html=True)
    st.subheader("Upload a PDF")
    st.markdown(
        '<div class="upload-hint">📄 <b>Bring your knowledge in.</b><br>'
        '<span style="color:#9fb4cf">Choose a PDF file to create a searchable knowledge base.</span></div>',
        unsafe_allow_html=True,
    )
    uploaded_file = st.file_uploader(
        "Choose a PDF document",
        type=["pdf"],
        help="Upload one PDF at a time. Uploading a different PDF replaces the current document index.",
        label_visibility="collapsed",
    )

with right_col:
    st.markdown('<div class="section-kicker">02 / Workspace status</div>', unsafe_allow_html=True)
    st.subheader("Document overview")
    if st.session_state.indexed:
        st.markdown(
            f"""
            <div class="panel">
                <div style="color:#91a9c7;font-size:.78rem;font-weight:700;text-transform:uppercase;letter-spacing:.1em">Active document</div>
                <div style="font-size:1.02rem;font-weight:700;color:#f1f6ff;margin:8px 0 16px;word-break:break-word">📄 {st.session_state.file_name}</div>
                <div style="display:flex;gap:26px;flex-wrap:wrap">
                    <div><div style="color:#91a9c7;font-size:.76rem">Pages</div><div style="font-size:1.65rem;font-weight:700;color:#fff">{st.session_state.total_pages}</div></div>
                    <div><div style="color:#91a9c7;font-size:.76rem">Text chunks</div><div style="font-size:1.65rem;font-weight:700;color:#fff">{st.session_state.total_chunks}</div></div>
                </div>
                <div style="margin-top:14px"><span class="status-pill">● Indexed and ready</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            """
            <div class="panel" style="min-height:172px;display:flex;flex-direction:column;justify-content:center">
                <div style="font-size:2rem;margin-bottom:8px">🗂️</div>
                <div style="font-weight:700;color:#edf4ff">No document indexed yet</div>
                <div style="font-size:.85rem;color:#91a9c7;margin-top:5px">Upload a PDF to build your searchable workspace.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

if uploaded_file is not None:
    file_bytes = uploaded_file.getvalue()
    current_hash = hashlib.sha256(file_bytes).hexdigest()

    if not st.session_state.indexed or st.session_state.file_hash != current_hash:
        with st.spinner("Reading your PDF and building its searchable knowledge base..."):
            temp_path = None
            try:
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
                    temp_file.write(file_bytes)
                    temp_path = temp_file.name

                loader = PyPDFLoader(temp_path)
                documents = loader.load()

                if not documents:
                    raise ValueError("No readable pages were found in this PDF.")

                splitter = RecursiveCharacterTextSplitter(
                    chunk_size=1000,
                    chunk_overlap=200,
                )
                chunks = splitter.split_documents(documents)

                if not chunks:
                    raise ValueError("No extractable text was found. The PDF may contain scanned images only.")

                embeddings = HuggingFaceEmbeddings(
                    model_name=EMBEDDING_MODEL,
                    model_kwargs={"device": "cpu"},
                    encode_kwargs={"normalize_embeddings": True},
                )

                # Remove the previous index only after the new PDF has been read.
                if os.path.exists(DB_DIR):
                    shutil.rmtree(DB_DIR)

                vectorstore = Chroma.from_documents(
                    documents=chunks,
                    embedding=embeddings,
                    persist_directory=DB_DIR,
                    collection_name=COLLECTION_NAME,
                )

                st.session_state.vectorstore = vectorstore
                st.session_state.total_pages = len(documents)
                st.session_state.total_chunks = len(chunks)
                st.session_state.file_hash = current_hash
                st.session_state.file_name = uploaded_file.name
                st.session_state.indexed = True
                st.session_state.messages = []
                st.success("Your PDF has been indexed successfully.")
                st.rerun()

            except Exception as exc:
                st.error(f"Could not process this PDF: {exc}")
            finally:
                if temp_path and os.path.exists(temp_path):
                    os.remove(temp_path)


# -------------------------------------------------------------------
# Chat interface
# -------------------------------------------------------------------
st.markdown("---")
st.markdown('<div class="section-kicker">03 / Ask your document</div>', unsafe_allow_html=True)
st.subheader("Document conversation")
st.caption("Ask a question about the uploaded PDF. Answers are generated using retrieved document context.")

if not st.session_state.indexed:
    st.info("Upload a PDF above to activate the chat.")
else:
    if not groq_api_key:
        st.warning("Configure GROQ_API_KEY in Streamlit Cloud Secrets to start asking questions.")

    # Render conversation history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    user_query = st.chat_input(
        "Ask something about your PDF...",
        disabled=not bool(groq_api_key),
    )

    if user_query:
        st.session_state.messages.append({"role": "user", "content": user_query})
        with st.chat_message("user"):
            st.markdown(user_query)

        with st.chat_message("assistant"):
            with st.spinner("Searching your document and preparing an answer..."):
                try:
                    results = st.session_state.vectorstore.similarity_search(user_query, k=5)
                    context_str = "\n\n".join(doc.page_content for doc in results)

                    llm = ChatGroq(
                        model="openai/gpt-oss-120b",
                        temperature=0,
                        api_key=groq_api_key,
                    )

                    prompt = ChatPromptTemplate.from_template(
                        """
                        You are a helpful PDF question-answering assistant.
                        Answer the question using only the provided context.
                        If the answer is not available in the context, clearly say
                        that you could not find the answer in the uploaded PDF.
                        Do not invent facts.

                        Context:
                        {context}

                        Question:
                        {question}

                        Answer:
                        """
                    )

                    chain = prompt | llm | StrOutputParser()
                    answer = chain.invoke(
                        {"context": context_str, "question": user_query}
                    )

                    st.markdown(answer)
                    st.session_state.messages.append(
                        {"role": "assistant", "content": answer}
                    )

                    with st.expander("🔎 View retrieved source passages"):
                        if results:
                            for index, doc in enumerate(results, start=1):
                                page_number = doc.metadata.get("page", 0) + 1
                                st.markdown(f"**Source {index} · Page {page_number}**")
                                st.write(doc.page_content[:700])
                                if index < len(results):
                                    st.markdown("---")
                        else:
                            st.caption("No relevant passages were retrieved.")

                except Exception as exc:
                    error_message = f"Something went wrong while generating the answer: {exc}"
                    st.error(error_message)

    if st.session_state.messages:
        if st.button("Clear conversation", use_container_width=False):
            st.session_state.messages = []
            st.rerun()

st.markdown("---")
st.markdown(
    """
    <div style="text-align:center;padding:8px 0 2px;color:#7186a3;font-size:.78rem">
        Astra AI Document Assistant · Intelligent answers from your documents
    </div>
    """,
    unsafe_allow_html=True,
)
