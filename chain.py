import os
from langchain_openai import ChatOpenAI
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from reranker import rerank_documents

from config import *

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

def get_rag_chain(retriver):
    
    llm = ChatOpenAI(
                    openai_api_key = os.environ.get('OPENAI_API_KEY'),
                    model = 'openai/gpt-4o-mini',
                    base_url = 'https://openrouter.ai/api/v1'
    )

    prompt = PromptTemplate(
        template = """
        You are a helpful assistant.

        Answer ONLY from the provided context.
        If the answer is not in the context, i dont know.    
        Context:
        {context}

        Question:
        {question}
        """,
        input_variables=['context','question']

    )

    def retriver_and_reranker(question):
        docs = retriver.invoke(question)
        
        reranked_docs = rerank_documents(question, docs, top_n = 3)

        return format_docs(reranked_docs)

    parser = StrOutputParser()

    rag_chain = (
        {
            "context": retriver_and_reranker,
            "question":RunnablePassthrough()
        }
        |prompt
        |llm
        |parser
    )

    return rag_chain