# src/models.py
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from src.exceptions import InitializationError

def initialize_models(api_key: str):
    """Initializes embeddings and ChatGroq instances."""
    if not api_key:
        raise InitializationError("Groq API Key is missing or empty.")
    
    try:
        # Initialize Embeddings
        embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        
        # Initialize Chat Model
        chat = ChatGroq(api_key=api_key, model="llama-3.3-70b-versatile", temperature=0)
        
        return embeddings, chat
    except Exception as e:
        raise InitializationError(f"Failed to initialize models: {e}")
