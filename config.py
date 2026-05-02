import os
from dotenv import load_dotenv

load_dotenv()

#Embedding model
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

#chroma db path
PERSIST_DIR = "./chroma_db"

#Chunk settings
CHUNK_SIZE = 500
CHUNK_OVERLAP = 80

#LLM Model 
LLM_MODEL = "gpt-4o-mini"
BASE_URL = "https://openrouter.ai/api/v1"

#OpenAI key
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")