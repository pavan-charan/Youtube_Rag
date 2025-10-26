from langchain_community.document_loaders import YoutubeLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from src.exceptions import TranscriptError

def create_db_from_youtube_video_url(video_url: str, embeddings: HuggingFaceEmbeddings):
    """Loads transcript, splits it, and creates a FAISS vector store."""
    try:
        # 1. Load Transcript
        loader = YoutubeLoader.from_youtube_url(video_url)
        transcript = loader.load()
        
        if not transcript:
             raise TranscriptError("Transcript loaded was empty. Check video URL or language availability.")

        # 2. Split Documents
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=2000, chunk_overlap=100)
        docs = text_splitter.split_documents(transcript)

        # 3. Create Vector Store
        db = FAISS.from_documents(docs, embeddings)
        return db
        
    except Exception as e:
        # Re-raise as a custom error
        raise TranscriptError(f"Failed to process video: {e}")
