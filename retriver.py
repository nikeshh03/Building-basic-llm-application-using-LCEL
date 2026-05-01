from langchain_classic.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from config import *

def get_retriver():
    embedding = HuggingFaceEmbeddings(
        model_name = EMBEDDING_MODEL
    )

    vectorstore = Chroma(
        embedding_function=embedding,
        persist_directory = PERSIST_DIR
    )

    retriever = vectorstore.as_retriever(
        search_type = "mmr",
        search_kwargs = {'k':5}
    )

    return retriever