import streamlit as st
import os
from dotenv import load_dotenv

# Import functions and exceptions from the new modular structure
from src.models import initialize_models
from src.data_loader import create_db_from_youtube_video_url
from src.rag_chain import get_response_from_query
from src.exceptions import InitializationError, TranscriptError, LLMGenerationError

# --- Setup and State Initialization ---

load_dotenv() # Load environment variables from .env

st.set_page_config(page_title="YouTube RAG App", layout="wide")
st.title("📹 YouTube Video Q&A with Groq ⚡")
st.markdown("Retrieval-Augmented Generation (RAG) powered by LangChain and Groq.")

# Initialize session state for RAG components
if 'initialized' not in st.session_state:
    st.session_state.initialized = False
    st.session_state.embeddings = None
    st.session_state.chat = None

# --- RAG Component Initialization (Cached) ---

@st.cache_resource(show_spinner=False)
def setup_rag_components(api_key):
    """Wrapper to initialize and cache the heavy RAG components."""
    try:
        return initialize_models(api_key)
    except InitializationError as e:
        st.error(f"Configuration Error: {e}")
        return None, None
    except Exception as e:
        st.error(f"Unexpected Initialization Error: {e}")
        return None, None

# Try to get and initialize models once
if not st.session_state.initialized:
    GROQ_API_KEY = os.getenv("GROQ_API_KEY")
    if GROQ_API_KEY:
        st.session_state.embeddings, st.session_state.chat = setup_rag_components(GROQ_API_KEY)
        if st.session_state.embeddings and st.session_state.chat:
            st.session_state.initialized = True
            st.sidebar.success("RAG Models Initialized!")
        else:
            st.sidebar.error("Failed to initialize RAG components.")
    else:
        st.sidebar.error("Please set GROQ_API_KEY in the .env file.")

# --- UI Layout ---

st.sidebar.header("Configuration")
if st.session_state.initialized:
    st.sidebar.markdown(f"**Model:** `llama-3.3-70b-versatile`")
    st.sidebar.markdown(f"**Embeddings:** `all-MiniLM-L6-v2`")
else:
    st.sidebar.warning("Waiting for API key and initialization...")

# Input Fields
video_url = st.text_input(
    "1. Enter YouTube Video URL:",
    value="https://youtu.be/sJ9kSzMbMRY?si=k4dnmxrt-yMkuSAy",
)

query = st.text_area(
    "2. Ask your question about the video's content:",
    value="What packages are recommended for setting up the environment?",
    height=100
)

# --- Execution Button and Logic ---

if st.button("Get Answer from Video 🚀"):
    if not st.session_state.initialized:
        st.error("RAG components are not initialized. Check your .env file and API key.")
    elif not video_url or not query:
        st.warning("Please provide both a video URL and a question.")
    else:
        # Clear previous outputs
        st.session_state.answer = None
        st.session_state.sources = None
        
        try:
            # Step 1: Create DB (Calls function from src.data_loader)
            with st.spinner("1. Fetching transcript and building Vector Store..."):
                db = create_db_from_youtube_video_url(video_url, st.session_state.embeddings)
            
            # Step 2: Query RAG Chain (Calls function from src.rag_chain)
            with st.spinner("2. Retrieving context and generating answer with Groq..."):
                response, docs = get_response_from_query(db, query, st.session_state.chat)
            
            st.session_state.answer = response
            st.session_state.sources = [d.page_content for d in docs]
            st.success("Query Complete!")

        except TranscriptError as e:
            st.error(f"Video Processing Error: {e}")
            st.info("Please ensure the video has an English transcript and the URL is correct.")
        except LLMGenerationError as e:
            st.error(f"LLM Connection Error: {e}")
            st.info("The generation failed. Please check your Groq API key or network stability.")
        except Exception as e:
            st.exception(f"An unexpected critical error occurred: {e}")

# --- Display Results ---

if 'answer' in st.session_state and st.session_state.answer:
    st.subheader("🤖 AI Answer")
    st.info(st.session_state.answer)

if 'sources' in st.session_state and st.session_state.sources:
    st.subheader("📄 Context Used for Answer")
    with st.expander("Click to view the source chunks retrieved from the transcript"):
        for i, chunk in enumerate(st.session_state.sources):
            st.markdown(f"**Chunk {i+1}:**")
            st.text(chunk)
