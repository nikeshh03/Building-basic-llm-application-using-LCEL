# 📄 Chat with your PDFs (Streaming + Reranker)

A modern Retrieval-Augmented Generation (RAG) application built with **Streamlit** and **LangChain** that allows you to chat with your PDF documents. It features streaming responses and a cross-encoder reranker for highly accurate document retrieval.

## ✨ Features

- **Multi-PDF Support**: Upload and process multiple PDF files at once.
- **Advanced Retrieval**: Uses HuggingFace embeddings (`all-MiniLM-L6-v2`) and a persistent Chroma vector database.
- **Reranking Pipeline**: Integrates a `CrossEncoder` (`ms-marco-MiniLM-L-6-v2`) to rerank retrieved documents, drastically improving the relevance of the context passed to the LLM.
- **Streaming Output**: Real-time token streaming in the chat interface for a responsive user experience.
- **Chat History**: Maintains conversation history within the Streamlit session.

## 🛠️ Tech Stack

- **UI Framework**: [Streamlit](https://streamlit.io/)
- **Orchestration**: [LangChain](https://python.langchain.com/) (LCEL)
- **Vector Database**: [Chroma](https://www.trychroma.com/)
- **Embeddings**: HuggingFace (`sentence-transformers`)
- **Reranker**: `sentence-transformers` CrossEncoder
- **LLM**: OpenAI API compatible endpoint (default: OpenRouter using `gpt-4o-mini`)
- **Document Loading**: PyMuPDF

## 📂 Project Structure

```text
├── app.py              # Streamlit application UI and chat interface
├── ingest.py           # PDF loading, chunking, and Vector DB creation
├── retriver.py         # Chroma VectorStore retriever setup
├── reranker.py         # CrossEncoder document reranking logic
├── chain.py            # LangChain LCEL pipeline (Retriever -> Reranker -> Prompt -> LLM)
├── config.py           # Application configurations and constants
├── .env                # Environment variables (API keys)
├── requirements.txt    # Python dependencies
└── chroma_db/          # Persistent Chroma database directory (auto-generated)
```

## 🚀 Getting Started

### 1. Clone the repository
```bash
git clone https://github.com/nikeshh03/Document-chat-application-using-langchain.git
cd Document-chat-application-using-langchain
```

### 2. Install dependencies
It is recommended to use a virtual environment.
```bash
pip install -r requirements.txt
```

### 3. Set up environment variables
Create a `.env` file in the root directory and add your API keys:
```env
OPENAI_API_KEY=your_openrouter_or_openai_api_key_here
HUGGINGFACEHUB_API_TOKEN=your_huggingface_api_token_here
```

### 4. Run the application
```bash
streamlit run app.py
```

## 💡 Usage

1. Launch the app in your browser (usually `http://localhost:8501`).
2. Upload one or more PDF files using the sidebar/uploader.
3. Click the **"process"** button to embed and store the documents in the Chroma database.
4. Once processed, start asking questions in the chat box!