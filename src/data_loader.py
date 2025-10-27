from langchain_community.document_loaders import YoutubeLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from src.exceptions import TranscriptError
import logging

logger = logging.getLogger(__name__)

def get_youtube_transcript(video_url: str, language_codes: list = None):
    """
    Tries to load YouTube transcript with language fallback.
    
    Args:
        video_url: URL of the YouTube video
        language_codes: List of language codes to try (e.g., ['en', 'es', 'fr'])
    
    Returns:
        List of document chunks containing the transcript
    """
    if language_codes is None:
        language_codes = ['en']  # Default to English
    
    # Try each language in order
    for lang in language_codes:
        try:
            print(f"🌐 Trying transcript in language: {lang}...")
            loader = YoutubeLoader.from_youtube_url(video_url, language=[lang])
            transcript = loader.load()
            if transcript:
                print(f"✅ Found transcript in {lang}")
                return transcript
        except Exception as e:
            print(f"⚠️ No transcript found in {lang}: {e}")
            continue
    
    # If specific languages failed, try to get any available transcript
    try:
        print("🌐 Trying to retrieve any available transcript...")
        loader = YoutubeLoader.from_youtube_url(video_url)
        transcript = loader.load()
        if transcript:
            print(f"✅ Retrieved transcript in fallback mode")
            return transcript
    except Exception as e:
        print(f"⚠️ Fallback attempt failed: {e}")
    
    # If everything fails, raise an error
    raise TranscriptError(
        f"No transcript available for the video {video_url}. "
        f"Tried languages: {language_codes}. "
        "The video may not have any transcripts available, or they may be in a different language."
    )

def create_db_from_youtube_video_url(video_url: str, embeddings: HuggingFaceEmbeddings, language_codes: list = None):
    """Loads transcript, splits it, and creates a FAISS vector store."""
    print(f"🎬 Processing video: {video_url}")
    logger.info(f"Processing video: {video_url}")
    
    try:
        # 1. Load Transcript with language fallback
        print("📝 Extracting transcript from YouTube...")
        transcript = get_youtube_transcript(video_url, language_codes)
        
        if not transcript:
             raise TranscriptError("Transcript loaded was empty. Check video URL or language availability.")

        print(f"✅ Transcript extracted ({len(transcript)} documents)")
        logger.info(f"Transcript extracted with {len(transcript)} documents")

        # 2. Split Documents
        print("✂️ Splitting transcript into chunks...")
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=200)
        docs = text_splitter.split_documents(transcript)
        print(f"📄 Created {len(docs)} text chunks")
        logger.info(f"Created {len(docs)} text chunks")

        # 3. Create Vector Store
        print("🧠 Creating vector embeddings and FAISS index...")
        db = FAISS.from_documents(docs, embeddings)
        print("✅ Vector store created successfully!")
        logger.info("Vector store created successfully")
        return db
        
    except Exception as e:
        print(f"❌ Error processing video: {e}")
        logger.error(f"Error processing video: {e}")
        # Re-raise as a custom error
        raise TranscriptError(f"Failed to process video: {e}")
