# src/rag_chain.py
# FIX: Updated import path to use langchain_community for vectorstores
from langchain_community.vectorstores import FAISS
# FIX: LLMChain is deprecated, using direct LLM invoke instead 
from langchain_groq import ChatGroq
from langchain_core.prompts import (
    ChatPromptTemplate,
    SystemMessagePromptTemplate,
    HumanMessagePromptTemplate
)
from src.exceptions import LLMGenerationError
import logging

logger = logging.getLogger(__name__)

def get_response_from_query(db: FAISS, query: str, chat: ChatGroq, k: int = 6):
    """Performs similarity search and runs the LLM chain."""
    print(f"🔍 Searching for relevant context (k={k})...")
    logger.info(f"Searching for relevant context with k={k}")
    
    try:
        # 1. Retrieve Context
        docs = db.similarity_search(query, k=k)
        docs_page_content = " ".join([d.page_content for d in docs])
        print(f"📚 Retrieved {len(docs)} relevant chunks")
        logger.info(f"Retrieved {len(docs)} relevant chunks")

        # 2. Define Prompt
        template = """You are an expert AI assistant specializing in analyzing YouTube video content. You have access to the video's transcript and should provide comprehensive, detailed, and insightful answers.

            Video Transcript Context: {docs}

            Instructions:
            1. Provide detailed, comprehensive answers that thoroughly address the user's question
            2. Use specific examples, quotes, or details from the transcript when relevant
            3. Structure your response with clear sections or bullet points when appropriate
            4. Explain concepts in depth and provide context where helpful
            5. If the question asks for a summary, provide a thorough overview covering all major points
            6. If the question asks for specific information, be as detailed as possible
            7. Always base your response on the factual information from the transcript
            8. If you don't have enough information to fully answer the question, explain what you can determine from the available transcript and mention what additional information would be helpful
            9. Aim for responses that are informative, engaging, and educational
            10. Use a conversational but professional tone

            Remember: The user is looking for valuable insights about the video content, so provide rich, detailed responses that demonstrate deep understanding of the material."""

        system_message_prompt = SystemMessagePromptTemplate.from_template(template)
        human_template = "Answer the following question: {question}"
        human_message_prompt = HumanMessagePromptTemplate.from_template(human_template)
        chat_prompt = ChatPromptTemplate.from_messages([system_message_prompt, human_message_prompt])

        # 3. Create and Invoke Chain (using modern LangChain approach)
        print("🤖 Generating response with LLM...")
        logger.info("Generating response with LLM")
        messages = chat_prompt.format_messages(question=query, docs=docs_page_content)
        response = chat.invoke(messages)
        response_text = response.content
        
        response_text = response_text.replace("\n", " ").strip()
        print(f"✅ Generated response ({len(response_text)} characters)")
        logger.info(f"Generated response with {len(response_text)} characters")
        
        return response_text, docs
    except Exception as e:
        print(f"❌ Error during LLM generation: {e}")
        logger.error(f"Error during LLM generation: {e}")
        # Raise a custom error if the LLM call or chain execution fails
        raise LLMGenerationError(f"Error during LLM generation: {e}")
