import os
import hashlib
import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate

st.set_page_config(page_title="RAG PDF Chatbot", page_icon="📚", layout="wide")
st.title("📚 Interactive PDF RAG Chatbot")

# API key
# gemini_api_key = st.sidebar.text_input("Enter your Gemini API Key:", type="password")
# Load Gemini API key from Streamlit Secrets
gemini_api_key = st.secrets["GOOGLE_API_KEY"]

st.sidebar.markdown(
    """
    ### How to run locally:
    1. Install dependencies: `pip install -r requirements.txt`
    2. Run: `streamlit run app.py`
    """
)

uploaded_file = st.file_uploader(
    "Upload your PDF document to start indexing:",
    type=["pdf"]
)

if not gemini_api_key:
    st.warning("Please enter your Gemini API key in the sidebar.")

if uploaded_file is not None:
    pdf_bytes = uploaded_file.getvalue()
    pdf_hash = hashlib.sha256(pdf_bytes).hexdigest()

    # Create/recreate the vector store when a new PDF is uploaded.
    if st.session_state.get("indexed_pdf_hash") != pdf_hash:
        with st.spinner("Indexing PDF... This may take a few minutes."):
            try:
                temp_pdf = "temp_uploaded.pdf"
                with open(temp_pdf, "wb") as pdf_file:
                    pdf_file.write(pdf_bytes)

                documents = PyPDFLoader(temp_pdf).load()
                splitter = RecursiveCharacterTextSplitter(
                    chunk_size=1000,
                    chunk_overlap=200
                )
                chunks = splitter.split_documents(documents)

                if not chunks:
                    st.error("No readable text was found in this PDF.")
                    st.stop()

                embeddings = HuggingFaceEmbeddings(
                    model_name="sentence-transformers/all-MiniLM-L6-v2",
                    model_kwargs={"device": "cpu"},
                    encode_kwargs={"normalize_embeddings": True}
                )

                st.session_state.vectorstore = Chroma.from_documents(
                    documents=chunks,
                    embedding=embeddings,
                    collection_name="handbook_collection"
                )
                st.session_state.indexed_pdf_hash = pdf_hash
                st.session_state.messages = []
                st.success(f"PDF indexed successfully ({len(chunks)} text chunks).")

            except Exception as e:
                st.error(f"PDF indexing failed: {type(e).__name__}: {e}")
                st.stop()

    # Show previous conversation
    if "messages" not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Process a new question. The retrieval/generation block must stay
    # inside this condition so user_query is defined only when submitted.
    user_query = st.chat_input("Ask a question about the uploaded PDF...")

    if user_query:
        if not gemini_api_key:
            st.error("A Gemini API key is required to ask a question.")
        else:
            st.session_state.messages.append({"role": "user", "content": user_query})
            with st.chat_message("user"):
                st.markdown(user_query)

            with st.chat_message("assistant"):
                with st.spinner("Searching the PDF and generating an answer..."):
                    try:
                        results = st.session_state.vectorstore.similarity_search(
                            user_query,
                            k=5
                        )
                        st.write("Retrieved documents:", len(results))

                        if not results:
                            answer = "I could not find relevant information in the uploaded document."
                            st.markdown(answer)
                        else:
                            context_str = "\n\n".join(
                                doc.page_content for doc in results
                            )

                            llm = ChatGoogleGenerativeAI(
                            model="gemini-3.8-flash",
                            api_key=gemini_api_key,
                            max_retries=2
                            )
                            
                            prompt = ChatPromptTemplate.from_messages([
                                (
                                    "system",
                                    "You are a helpful AI assistant. Answer using ONLY the provided context. "
                                    "If the answer is not available in the context, say that the uploaded "
                                    "document does not contain sufficient information. Do not invent information."
                                ),
                                (
                                    "human",
                                    "Context:\n{context}\n\nQuestion:\n{question}\n\nAnswer:"
                                )
                            ])

                            chain = prompt | llm
                            response = chain.invoke({
                                "context": context_str,
                                "question": user_query
                            })
                            st.write("Gemini response generated successfully!")
                            
                            answer = response.content
                            if not isinstance(answer, str):
                                answer = "\n".join(
                                    item.get("text", "") if isinstance(item, dict) else str(item)
                                    for item in answer
                                )

                            st.markdown(answer)

                            with st.expander("📚 View Source Chunks"):
                                for i, doc in enumerate(results, start=1):
                                    page_number = doc.metadata.get("page", 0) + 1
                                    st.markdown(f"**Source {i} | Page {page_number}**")
                                    st.caption(doc.metadata.get("source", "PDF document"))
                                    st.write(doc.page_content[:500])
                                    st.divider()

                        st.session_state.messages.append({
                            "role": "assistant",
                            "content": answer
                        })

                    except Exception as e:
                        print(f"Gemini RAG Error: {type(e).__name__}: {e}")
                        st.error("Gemini could not generate the answer. Please check Manage App → Logs for details.")
else:
    st.info("Upload a PDF to begin chatting with its contents.")
