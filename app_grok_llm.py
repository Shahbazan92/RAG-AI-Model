import streamlit as st
import os
import shutil
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Configure page styling and setup
st.set_page_config(page_title="RAG PDF Chatbot", page_icon="📚", layout="wide")

# Inject Custom CSS for visual enhancements
st.markdown("""
    <style>
    .main {
        background-color: #f7f9fc;
    }
    .stButton>button {
        background-color: #4B6EAF;
        color: white;
        border-radius: 8px;
        border: none;
        padding: 8px 16px;
    }
    .stButton>button:hover {
        background-color: #3b5998;
        color: white;
    }
    .header-box {
        background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%);
        padding: 30px;
        border-radius: 12px;
        color: white;
        margin-bottom: 25px;
        box-shadow: 0 4px 15px rgba(0,0,0,0.1);
    }
    .metric-card {
        background-color: white;
        padding: 15px;
        border-radius: 8px;
        border-left: 5px solid #2a5298;
        box-shadow: 0 2px 10px rgba(0,0,0,0.05);
    }
    </style>
""", unsafe_allowed_html=True)

# Header banner
st.markdown("""
    <div class='header-box'>
        <h1 style='margin:0; font-size: 2.5rem;'>📚 Premium PDF RAG Intelligence</h1>
        <p style='margin:5px 0 0 0; opacity: 0.9; font-size: 1.1rem;'>Ask instant, accurate context-aware questions from your document files.</p>
    </div>
""", unsafe_allowed_html=True)

# Sidebar parameters
st.sidebar.image("https://img.icons8.com/clouds/100/database.png", width=100)
st.sidebar.title("⚙️ Controls & Keys")

groq_api_key = st.sidebar.text_input("Enter your Groq API Key:", type="password")
if groq_api_key:
    os.environ["GROQ_API_KEY"] = groq_api_key

st.sidebar.markdown("""
---
### 💡 Instructions:
1. Provide your **Groq API Key**.
2. Upload any book or reference file (PDF).
3. Use the query box below to chat seamlessly!
""")

DB_DIR = "./chroma_db_app"

# Warning if no key provided
if not groq_api_key:
    st.warning("⚠️ Please provide your Groq API Key in the sidebar controls to activate search processing.")

# Upload layout container
upload_col, stats_col = st.columns([2, 1])

with upload_col:
    uploaded_file = st.file_uploader("Drag & Drop your target PDF here:", type=["pdf"])

if uploaded_file:
    temp_pdf = "temp_uploaded.pdf"
    with open(temp_pdf, "wb") as f:
        f.write(uploaded_file.getbuffer())

    # Init DB and Index once
    if "indexed" not in st.session_state:
        with st.spinner("🤖 Reading and indexing your documents... Please wait."):
            if os.path.exists(DB_DIR):
                shutil.rmtree(DB_DIR)

            loader = PyPDFLoader(temp_pdf)
            documents = loader.load()
            
            splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
            chunks = splitter.split_documents(documents)

            embeddings = HuggingFaceEmbeddings(
                model_name="sentence-transformers/all-MiniLM-L6-v2",
                model_kwargs={"device": "cpu"},
                encode_kwargs={"normalize_embeddings": True}
            )

            st.session_state.vectorstore = Chroma.from_documents(
                documents=chunks,
                embedding=embeddings,
                persist_directory=DB_DIR,
                collection_name="handbook_collection"
            )
            
            st.session_state.total_pages = len(documents)
            st.session_state.total_chunks = len(chunks)
            st.session_state.indexed = True
            st.success("✅ Database configuration built successfully!")

    # Render document metrics beautifully
    if "indexed" in st.session_state:
        with stats_col:
            st.markdown(f"""
                <div class='metric-card'>
                    <h5 style='margin:0; color:#555;'>📈 Document Stats</h5>
                    <p style='margin:8px 0 2px 0;'><b>Total Pages:</b> {st.session_state.total_pages}</p>
                    <p style='margin:0;'><b>Chunks Created:</b> {st.session_state.total_chunks}</p>
                </div>
            """, unsafe_allowed_html=True)

    # Setup Chat
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Display current session messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Prompt input
    if user_query := st.chat_input("Type your query here..."):
        if not groq_api_key:
            st.error("A valid Groq API Key is required to submit a query!")
        else:
            st.session_state.messages.append({"role": "user", "content": user_query})
            with st.chat_message("user", avatar="👤"):
                st.markdown(user_query)

            with st.chat_message("assistant", avatar="🤖"):
                with st.spinner("Running Semantic Search & Generation..."):
                    # Vector Similarity Query
                    results = st.session_state.vectorstore.similarity_search(user_query, k=5)
                    context_str = "\n\n".join(doc.page_content for doc in results)

                    # Initialize Groq Engine
                    llm = ChatGroq(
                        model="openai/gpt-oss-120b",
                        temperature=0,
                        api_key=groq_api_key
                    )

                    prompt = ChatPromptTemplate.from_template("""
                    Answer the question using only the provided context.

                    If the answer is not available in the context,
                    say that you could not find the answer in the PDF.

                    Context:
                    {context}

                    Question:
                    {question}

                    Answer:
                    """)

                    chain = prompt | llm | StrOutputParser()
                    answer = chain.invoke({"context": context_str, "question": user_query})

                    # Display Response
                    st.markdown(answer)
                    st.session_state.messages.append({"role": "assistant", "content": answer})

                    # Source Documents references display
                    with st.expander("🔍 View Context Sources"):
                        for i, doc in enumerate(results):
                            st.markdown(f"**Source Chunk {i+1} (Page {doc.metadata.get('page', 0) + 1})**")
                            st.text(doc.page_content[:350] + "...")
                            st.markdown("---")
