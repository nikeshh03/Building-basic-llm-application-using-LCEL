# Building PDF RAG Pipeline chat application using langchain and streamlit


Project structure

rag_chroma_app/
│
├── app.py                # Streamlit UI
├── ingest.py            # PDF loading + chunking + DB creation
├── retriever.py         # Retrieval logic
├── chain.py             # RAG chain
├── config.py            # Configurations
│
├── chroma_db/           # Persistent vector DB (auto-created)
│
└── requirements.txt