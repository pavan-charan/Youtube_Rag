# src/models.py
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from src.exceptions import InitializationError
import logging

logger = logging.getLogger(__name__)

def initialize_models(api_key: str):
    """Initializes embeddings and ChatGroq instances."""
    print("🔧 Initializing AI models...")
    logger.info("Initializing AI models")
    
    if not api_key:
        print("❌ No API key provided")
        raise InitializationError("Groq API Key is missing or empty.")
    
    try:
        # Initialize Embeddings
        print("🧠 Loading HuggingFace embeddings model...")
        embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        print("✅ Embeddings model loaded")
        logger.info("Embeddings model loaded successfully")
        
        # Initialize Chat Model
        print("🤖 Initializing Groq LLM...")
        chat = ChatGroq(api_key=api_key, model="llama-3.3-70b-versatile", temperature=0)
        print("✅ LLM initialized")
        logger.info("LLM initialized successfully")
        
        return embeddings, chat
    except Exception as e:
        print(f"❌ Failed to initialize models: {e}")
        logger.error(f"Failed to initialize models: {e}")
        raise InitializationError(f"Failed to initialize models: {e}")
