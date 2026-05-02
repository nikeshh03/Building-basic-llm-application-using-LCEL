import os
from dotenv import load_dotenv
load_dotenv()

import streamlit as st
from ingest import load_pdf, split_documents, create_vectorstore
from retriver import get_retriver
from chain import get_rag_chain

st.title("💬 Chat with your PDFs (Streaming + Reranker)")

#chat history

if "messages" not in st.session_state:
    st.session_state.messages = []

uploaded_files = st.file_uploader(
    "upload PDFs",
    type="pdf",
    accept_multiple_files=True
)

if st.button("process"):
    if uploaded_files:
        docs = load_pdf(uploaded_files)
        chunks = split_documents(docs)
        create_vectorstore(chunks)
        st.success("PDF processed")

    else:
        st.warning("upload files firsy")

#display chat history

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# User input
if prompt := st.chat_input("Ask something..."):

    # Save user message
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate response
    with st.chat_message("assistant"):

        retriever = get_retriver()
        chain = get_rag_chain(retriever)

        response_placeholder = st.empty()
        full_response = ""

        # 🔥 STREAMING OUTPUT
        for chunk in chain.stream(prompt):
            full_response += chunk
            response_placeholder.markdown(full_response)

        # Save assistant response
        st.session_state.messages.append(
            {"role": "assistant", "content": full_response}
        )