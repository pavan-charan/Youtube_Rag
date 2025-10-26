# src/exceptions.py

class RAGCoreError(Exception):
    """Base class for RAG core errors."""
    pass

class InitializationError(RAGCoreError):
    """Raised when models (LLM/Embeddings) fail to initialize."""
    pass

class TranscriptError(RAGCoreError):
    """Raised when transcript loading or processing fails."""
    pass

class LLMGenerationError(RAGCoreError):
    """Raised when the LLM call or chain execution fails."""
    pass
