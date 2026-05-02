from langchain_community.document_loaders import PyMuPDFLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_classic.vectorstores import Chroma
from langchain_classic.text_splitter import RecursiveCharacterTextSplitter
import os
from config import *

def load_pdf(uploaded_files):

    """
    This function loads the multiple PDFs comming from streamlit and prepare them for the text spliting 
    """

    documents = []

    for file in uploaded_files:
        temp_path = f"temp_{file.name}"

        with open(temp_path,"wb") as f:
            f.write(file.getvalue())

        loader = PyMuPDFLoader(temp_path)
        docs = loader.load()

        for doc in docs:
            doc.metadata["source"] = file.name

        documents.extend(docs)

        os.remove(temp_path)

    return documents

def split_documents(documents):

    """
    This function splits the document into chunks using recursive text splitter
    """
    
    splitter = RecursiveCharacterTextSplitter(
        chunk_size = CHUNK_SIZE,
        chunk_overlap = CHUNK_OVERLAP

    )

    return splitter.split_documents(documents)

def create_vectorstore(chunks):

    """
    This function creates vector store to store the chunks and vector embeddings created after splitting document
    """

    embeddings = HuggingFaceEmbeddings(
        model_name = EMBEDDING_MODEL
    )

    vectorstore = Chroma.from_documents(
        documents = chunks,
        embedding = embeddings,
        persist_directory = PERSIST_DIR
    )

    vectorstore.persist()