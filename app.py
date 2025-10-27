import streamlit as st
import os
import logging
from datetime import datetime
from dotenv import load_dotenv

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Import functions and exceptions from the new modular structure
from src.models import initialize_models
from src.data_loader import create_db_from_youtube_video_url
from src.rag_chain import get_response_from_query
from src.exceptions import InitializationError, TranscriptError, LLMGenerationError

# --- Setup and State Initialization ---

load_dotenv() # Load environment variables from .env

st.set_page_config(
    page_title="YouTube RAG Chatbot", 
    page_icon="🤖", 
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for styling
st.markdown("""
<style>
    .main-header {
        text-align: center;
        padding: 2rem 0;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        border-radius: 10px;
        margin-bottom: 2rem;
    }
    .video-info {
        background-color: #1e1e1e;
        padding: 1rem;
        border-radius: 10px;
        margin-bottom: 1rem;
        border-left: 4px solid #667eea;
    }
</style>
""", unsafe_allow_html=True)

# Main header
st.markdown("""
<div class="main-header">
    <h1>🤖 YouTube RAG Chatbot</h1>
    <p>Ask questions about any YouTube video and get intelligent answers powered by AI</p>
</div>
""", unsafe_allow_html=True)

# Initialize session state for RAG components and conversation
if 'initialized' not in st.session_state:
    st.session_state.initialized = False
    st.session_state.embeddings = None
    st.session_state.chat = None

# Initialize conversation history
if 'conversation_history' not in st.session_state:
    st.session_state.conversation_history = []

# Initialize current video context
if 'current_video_url' not in st.session_state:
    st.session_state.current_video_url = None
if 'current_video_db' not in st.session_state:
    st.session_state.current_video_db = None
if 'clear_video_url' not in st.session_state:
    st.session_state.clear_video_url = False
if 'saved_conversations' not in st.session_state:
    st.session_state.saved_conversations = {}

# --- RAG Component Initialization (Cached) ---

@st.cache_resource(show_spinner=False)
def setup_rag_components(api_key):
    """Wrapper to initialize and cache the heavy RAG components."""
    print("🚀 Initializing RAG components...")
    logger.info("Starting RAG component initialization")
    try:
        print("📦 Loading models (embeddings + LLM)...")
        embeddings, chat = initialize_models(api_key)
        print("✅ RAG components initialized successfully!")
        logger.info("RAG components initialized successfully")
        return embeddings, chat
    except InitializationError as e:
        print(f"❌ Configuration Error: {e}")
        logger.error(f"Configuration Error: {e}")
        st.error(f"Configuration Error: {e}")
        return None, None
    except Exception as e:
        print(f"❌ Unexpected Initialization Error: {e}")
        logger.error(f"Unexpected Initialization Error: {e}")
        st.error(f"Unexpected Initialization Error: {e}")
        return None, None

# Try to get and initialize models once
if not st.session_state.initialized:
    print("🔑 Checking for API key...")
    GROQ_API_KEY = os.getenv("GROQ_API_KEY")
    if GROQ_API_KEY:
        print("✅ API key found, initializing models...")
        st.session_state.embeddings, st.session_state.chat = setup_rag_components(GROQ_API_KEY)
        if st.session_state.embeddings and st.session_state.chat:
            st.session_state.initialized = True
            print("🎉 App ready for use!")
            st.sidebar.success("RAG Models Initialized!")
        else:
            print("❌ Failed to initialize RAG components")
            st.sidebar.error("Failed to initialize RAG components.")
    else:
        print("❌ No API key found in environment")
        st.sidebar.error("Please set GROQ_API_KEY in the .env file.")

# --- Sidebar Configuration ---
with st.sidebar:
    st.header("⚙️ Configuration")
    
    if st.session_state.initialized:
        st.success("✅ RAG Models Initialized!")
        st.markdown(f"**🤖 Model:** `llama-3.3-70b-versatile`")
        st.markdown(f"**🧠 Embeddings:** `all-MiniLM-L6-v2`")
    else:
        st.error("❌ RAG components not initialized")
        st.info("Please check your .env file and API key.")
    
    st.divider()
    
    # Video URL input
    st.subheader("📹 Video Setup")
    
    # Initialize language preference
    if 'preferred_languages' not in st.session_state:
        st.session_state.preferred_languages = ['en']
    
    # Language selection
    st.markdown("**🌐 Transcript Language Priority:**")
    language_options = {
        "English (en)": "en",
        "Spanish (es)": "es",
        "French (fr)": "fr",
        "German (de)": "de",
        "Hindi (hi)": "hi",
        "Telugu (te)": "te",
        "Chinese (zh)": "zh",
        "Japanese (ja)": "ja",
        "Portuguese (pt)": "pt",
        "Russian (ru)": "ru"
    }
    
    selected_languages = st.multiselect(
        "Select preferred transcript languages (will try in order):",
        options=list(language_options.keys()),
        default=["English (en)"],
        help="Select languages in order of preference. The app will try each language until it finds an available transcript."
    )
    
    # Convert selected languages to codes
    st.session_state.preferred_languages = [language_options[lang] for lang in selected_languages]
    
    st.caption("💡 If your preferred language isn't available, the app will try to retrieve any available transcript.")
    
    st.divider()
    
    # Video URL input with proper clearing and loading
    # Set default value based on current video URL or clear flag
    if st.session_state.clear_video_url:
        default_value = ""
        st.session_state.clear_video_url = False
    elif st.session_state.current_video_url:
        default_value = st.session_state.current_video_url
    else:
        default_value = ""
    
    video_url = st.text_input(
        "Enter YouTube Video URL:",
        value=default_value,
        placeholder="https://youtube.com/watch?v=...",
        help="Paste any YouTube video URL to start chatting about it"
    )
    
    # Load video button
    if st.button("🔄 Load Video", type="primary"):
        if video_url and st.session_state.initialized:
            print(f"🎬 Loading video: {video_url}")
            logger.info(f"Loading video: {video_url}")
            with st.spinner("🔄 Processing video transcript..."):
                try:
                    print("📝 Extracting transcript and creating vector store...")
                    st.session_state.current_video_db = create_db_from_youtube_video_url(
                        video_url, st.session_state.embeddings, st.session_state.preferred_languages
                    )
                    st.session_state.current_video_url = video_url
                    st.session_state.conversation_history = []  # Clear conversation for new video
                    print("✅ Video loaded successfully!")
                    logger.info("Video loaded successfully")
                    st.success("✅ Video loaded successfully!")
                except TranscriptError as e:
                    print(f"❌ Video Error: {e}")
                    logger.error(f"Video Error: {e}")
                    st.error(f"❌ Video Error: {e}")
                except Exception as e:
                    print(f"❌ Unexpected Error: {e}")
                    logger.error(f"Unexpected Error: {e}")
                    st.error(f"❌ Unexpected Error: {e}")
        elif not st.session_state.initialized:
            print("❌ RAG components not initialized")
            st.error("❌ Please initialize RAG components first")
        else:
            print("⚠️ No video URL provided")
            st.warning("⚠️ Please enter a video URL")
    
    st.divider()
    
    # Conversation management
    st.subheader("💾 Conversation History")
    
    # Show conversation count
    if st.session_state.saved_conversations:
        st.info(f"📚 {len(st.session_state.saved_conversations)} saved conversation(s)")
    
    # Save current conversation
    if st.session_state.current_video_url and st.session_state.conversation_history:
        if st.button("💾 Save Current Conversation", type="secondary"):
            video_id = st.session_state.current_video_url.split('v=')[1].split('&')[0] if 'v=' in st.session_state.current_video_url else st.session_state.current_video_url
            st.session_state.saved_conversations[video_id] = {
                'url': st.session_state.current_video_url,
                'conversation': st.session_state.conversation_history.copy(),
                'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M")
            }
            print(f"💾 Conversation saved for video: {video_id}")
            st.success("✅ Conversation saved!")
    
    # Load saved conversation
    if st.session_state.saved_conversations:
        st.markdown("**📺 Load Saved Conversation:**")
        for i, (video_id, data) in enumerate(st.session_state.saved_conversations.items()):
            col1, col2 = st.columns([4, 1])
            with col1:
                display_text = f"📺 {data['url'][:50]}... ({data.get('timestamp', 'Unknown time')})"
                if st.button(display_text, key=f"load_{video_id}"):
                    st.session_state.current_video_url = data['url']
                    st.session_state.conversation_history = data['conversation'].copy()
                    st.session_state.clear_video_url = False  # Don't clear URL when loading
                    print(f"📺 Loaded conversation for: {data['url']}")
                    st.rerun()
            with col2:
                if st.button("🗑️", key=f"delete_{video_id}", help="Delete this conversation"):
                    del st.session_state.saved_conversations[video_id]
                    print(f"🗑️ Deleted conversation: {video_id}")
                    st.rerun()
    else:
        st.info("No saved conversations yet. Start chatting and save your conversations!")
    
    # Clear conversation button
    if st.button("🗑️ Clear Conversation", type="secondary"):
        print("🗑️ Clearing conversation history")
        logger.info("Clearing conversation history")
        st.session_state.conversation_history = []
        st.rerun()
    
    # Show current video info
    if st.session_state.current_video_url:
        st.markdown("**Current Video:**")
        st.code(st.session_state.current_video_url, language=None)

# --- Main Chat Interface ---
col1, col2 = st.columns([3, 1])

with col1:
    st.subheader("💬 Chat with the Video")

# Display conversation history
if st.session_state.conversation_history:
    for message in st.session_state.conversation_history:
        if message["role"] == "user":
            with st.chat_message("assistant", avatar="👤"):
                st.write(message["content"])
        else:
            with st.chat_message("user", avatar="🤖"):
                st.write(message["content"])
else:
    st.info("👋 Hi! Load a YouTube video and start asking questions about it!")

# Chat input
with st.form("chat_form", clear_on_submit=True):
    user_question = st.text_area(
        "Ask a question about the video:",
        placeholder="What is this video about? What are the main points discussed?",
        height=100,
        help="Ask any question about the video content"
    )
    
    col1, col2, col3 = st.columns([1, 1, 2])
    with col1:
        submit_button = st.form_submit_button("💬 Send", type="primary")
    with col2:
        if st.form_submit_button("🔄 Load New Video"):
            st.session_state.current_video_url = None
            st.session_state.current_video_db = None
            st.session_state.conversation_history = []
            st.session_state.clear_video_url = True  # Flag to clear URL
            st.rerun()

# Process user question
if submit_button and user_question:
    print(f"💬 User asked: {user_question}")
    logger.info(f"User question: {user_question}")
    
    if not st.session_state.initialized:
        print("❌ RAG components not initialized")
        st.error("❌ RAG components are not initialized. Please check your configuration.")
    elif not st.session_state.current_video_db:
        print("⚠️ No video loaded")
        st.warning("⚠️ Please load a video first using the sidebar.")
    else:
        # Add user message to conversation
        st.session_state.conversation_history.append({
            "role": "user",
            "content": user_question,
            "timestamp": datetime.now()
        })
        
        # Get AI response
        print("🤔 Processing question with RAG...")
        logger.info("Processing question with RAG")
        with st.spinner("🤔 Thinking about your question..."):
            try:
                print("🔍 Searching for relevant context...")
                response, docs = get_response_from_query(
                    st.session_state.current_video_db, 
                    user_question, 
                    st.session_state.chat
                )
                
                print(f"✅ Generated response (length: {len(response)} characters)")
                print(f"📚 Found {len(docs)} relevant source chunks")
                logger.info(f"Generated response with {len(docs)} source chunks")
                
                # Add AI response to conversation
                st.session_state.conversation_history.append({
                    "role": "assistant",
                    "content": response,
                    "timestamp": datetime.now(),
                    "sources": [d.page_content for d in docs]
                })
                
                print("💬 Response added to conversation history")
                st.rerun()
                
            except LLMGenerationError as e:
                print(f"❌ AI Error: {e}")
                logger.error(f"AI Error: {e}")
                st.error(f"❌ AI Error: {e}")
            except Exception as e:
                print(f"❌ Unexpected Error: {e}")
                logger.error(f"Unexpected Error: {e}")
                st.error(f"❌ Unexpected Error: {e}")

# Show sources for the last AI response
if (st.session_state.conversation_history and 
    st.session_state.conversation_history[-1]["role"] == "assistant" and
    "sources" in st.session_state.conversation_history[-1]):
    
    with st.expander("📚 View Sources Used for Last Answer", expanded=False):
        sources = st.session_state.conversation_history[-1]["sources"]
        for i, chunk in enumerate(sources):
            st.markdown(f"**Source {i+1}:**")
            st.text(chunk)
            st.divider()
