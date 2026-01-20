import streamlit as st
import os
import time
from dotenv import load_dotenv

# Langchain & NVIDIA Imports
from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings, ChatNVIDIA
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain.chains import create_retrieval_chain

# Load environment variables
load_dotenv()
os.environ['NVIDIA_API_KEY'] = os.getenv("NVIDIA_API_KEY")

# 1. Page Configuration
st.set_page_config(page_title="Nvidia NIM Demo", layout="wide")
st.title("Nvidia NIM Demo")

# 2. Initialize LLM
llm = ChatNVIDIA(model="meta/llama3-70b-instruct")

# 3. Define Prompt Template
prompt = ChatPromptTemplate.from_template(
"""
Answer the questions based on the provided context only.
Please provide the most accurate response based on the question.
<context>
{context}
<context>
Questions: {input}
"""
)

# 4. Vector Embedding Function
def vector_embedding():
    if "vectors" not in st.session_state:
        with st.spinner("Creating Vector Embeddings..."):
            # Initialize Embeddings
            st.session_state.embeddings = NVIDIAEmbeddings()
            
            # Data Ingestion
            st.session_state.loader = PyPDFDirectoryLoader("./us-census")
            
            # Document Loading
            st.session_state.docs = st.session_state.loader.load()
            
            # Chunk Creation
            st.session_state.text_splitter = RecursiveCharacterTextSplitter(chunk_size=700, chunk_overlap=50)
            
            # Splitting (Taking first 30 pages for demo purposes)
            st.session_state.final_documents = st.session_state.text_splitter.split_documents(st.session_state.docs[:30])
            
            # Vector Store Creation
            st.session_state.vectors = FAISS.from_documents(st.session_state.final_documents, st.session_state.embeddings)
            st.success("Vector Store DB Is Ready")

# 5. UI Layout
prompt1 = st.text_input("Enter Your Question From Documents")

if st.button("Documents Embedding"):
    vector_embedding()

# 6. Retrieval Logic (The "Fix" is the 'if "vectors" in st.session_state' check)
if prompt1:
    if "vectors" not in st.session_state:
        st.error("Please click 'Documents Embedding' first to initialize the database.")
    else:
        # Create Chains
        document_chain = create_stuff_documents_chain(llm, prompt)
        retriever = st.session_state.vectors.as_retriever()
        retrieval_chain = create_retrieval_chain(retriever, document_chain)
        
        # Performance Tracking & Response
        start = time.process_time()
        response = retrieval_chain.invoke({'input': prompt1})
        process_time = time.process_time() - start
        
        st.write(f"**Response Time:** {process_time:.2f} seconds")
        st.write(response['answer'])

        # Context Expander
        with st.expander("Document Similarity Search (Source Chunks)"):
            for i, doc in enumerate(response["context"]):
                st.write(doc.page_content)
                st.write("--------------------------------")