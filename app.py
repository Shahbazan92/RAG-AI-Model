import streamlit as st
import os
import shutil
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate

st.set_page_config(page_title="RAG PDF Chatbot", page_icon="📚", layout="wide")
st.title("📚 Interactive PDF RAG Chatbot")

# Configure Gemini API Key via sidebar input
gemini_api_key = st.sidebar.text_input("Enter your Gemini API Key:", type="password")
if gemini_api_key:
    os.environ["GOOGLE_API_KEY"] = gemini_api_key

st.sidebar.markdown("""
### How to run locally:
1. Install dependencies:
   `pip install -r requirements.txt`
2. Run the application:
   `streamlit run app.py`
""")

# Database persistence directory for Streamlit application run
DB_DIR = "./chroma_db_app"

# Ensure user provides API Key
if not gemini_api_key:
    st.warning("⚠️ Please enter your Gemini API Key in the sidebar to initiate the session.")

# Upload PDF file
uploaded_file = st.file_uploader("Upload your PDF document to start indexing:", type=["pdf"])

if uploaded_file:
    # Save uploaded file temporarily for indexing
    temp_pdf = "temp_uploaded.pdf"
    with open(temp_pdf, "wb") as f:
        f.write(uploaded_file.getbuffer())
    
    # Init DB and Index once
    if "indexed" not in st.session_state:
        with st.spinner("Indexing document... This might take a moment depending on length."):
            # Clear old runtime vector directories
            if os.path.exists(DB_DIR):
                shutil.rmtree(DB_DIR)
                
            # Load & split document
            loader = PyPDFLoader(temp_pdf)
            documents = loader.load()
            
            splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
            chunks = splitter.split_documents(documents)
            
            # Download/load embedding model
            embeddings = HuggingFaceEmbeddings(
                model_name="sentence-transformers/all-MiniLM-L6-v2",
                model_kwargs={"device": "cpu"},
                encode_kwargs={"normalize_embeddings": True}
            )
            
            # Set up vector store
            st.session_state.vectorstore = Chroma.from_documents(
                documents=chunks,
                embedding=embeddings,
                persist_directory=DB_DIR,
                collection_name="handbook_collection"
            )
            st.session_state.indexed = True
            st.success("✅ Document indexed successfully!")
            
    # Setup Chat Session
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Display conversational thread
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Process live user input
    if user_query := st.chat_input("Ask a question about the document..."):
        if not gemini_api_key:
            st.error("API Key is required to submit a query.")
        else:
            st.session_state.messages.append({"role": "user", "content": user_query})
            with st.chat_message("user"):
                st.markdown(user_query)

            # Execute Search & Generation Chain
            
# Execute Search & Generation Chain

with st.chat_message("assistant"):

    with st.spinner("Searching document and generating answer..."):

        try:

            # 1. Retrieve relevant document chunks
            results = st.session_state.vectorstore.similarity_search(
                user_query,
                k=5
            )

            if not results:
                st.warning("No relevant information found.")
                st.stop()

            # 2. Prepare context
            context_str = "\n\n".join(
                doc.page_content for doc in results
            )

            # 3. Initialize current Gemini model
            llm = ChatGoogleGenerativeAI(
                model="gemini-3.8-flash",
                api_key=gemini_api_key,
                temperature=0,
                max_retries=2
            )

            # 4. Create prompt
            prompt = ChatPromptTemplate.from_messages([
                (
                    "system",
                    """You are a helpful AI assistant.

                    Answer using ONLY the provided context.

                    If the answer is not available in the context,
                    say that the uploaded document does not contain
                    sufficient information.

                    Do not invent information.
                    Ensure accuracy and clarity."""
                ),
                (
                    "human",
                    """Context:
                    {context}

                    Question:
                    {question}

                    Answer:"""
                )
            ])

            # 5. Create RAG chain
            chain = prompt | llm

            # 6. Generate answer
            response = chain.invoke({
                "context": context_str,
                "question": user_query
            })

            answer = response.content

            # Handle string or block-based response content
            if not isinstance(answer, str):
                answer = "\n".join(
                    block.get("text", "")
                    if isinstance(block, dict)
                    else str(block)
                    for block in answer
                )

            # 7. Display answer
            st.markdown(answer)

            # 8. Save answer in chat history
            st.session_state.messages.append({
                "role": "assistant",
                "content": answer
            })

            # 9. Display source chunks
            with st.expander("📚 View Source Chunks"):

                for i, doc in enumerate(results):

                    page = doc.metadata.get("page", 0) + 1

                    st.markdown(
                        f"**Source {i+1} | Page {page}**"
                    )

                    st.caption(
                        doc.metadata.get("source", "PDF document")
                    )

                    st.write(doc.page_content[:500])

                    st.divider()

        except Exception as e:

            # Detailed error goes to Streamlit Cloud logs
            print(
                f"Gemini RAG Error: {type(e).__name__}: {e}"
            )

            st.error(
                "Gemini could not generate the answer. "
                "Please check the application logs."
            )

            st.info(
                "Open Manage App → Logs to see the original "
                "Google API error."
            )

                    
                    # Show Source Snippets in clean expander
                    with st.expander("View Source Chunks"):
                        for i, doc in enumerate(results):
                            st.markdown(f"**Source {i+1} (Page {doc.metadata.get('page', 0) + 1})**")
                            st.text(doc.page_content[:300] + "...")
                            st.markdown("---")
