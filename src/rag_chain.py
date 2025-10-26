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

def get_response_from_query(db: FAISS, query: str, chat: ChatGroq, k: int = 4):
    """Performs similarity search and runs the LLM chain."""
    try:
        # 1. Retrieve Context
        docs = db.similarity_search(query, k=k)
        docs_page_content = " ".join([d.page_content for d in docs])

        # 2. Define Prompt
        template = """You are a helpful assistant that can answer questions about youtube videos
            based on the video's transcript: {docs}

            Only use the factual information from the transcript to answer the question.

            If you feel like you don't have enough information to answer the question, say "I don't know"."""

        system_message_prompt = SystemMessagePromptTemplate.from_template(template)
        human_template = "Answer the following question: {question}"
        human_message_prompt = HumanMessagePromptTemplate.from_template(human_template)
        chat_prompt = ChatPromptTemplate.from_messages([system_message_prompt, human_message_prompt])

        # 3. Create and Invoke Chain (using modern LangChain approach)
        messages = chat_prompt.format_messages(question=query, docs=docs_page_content)
        response = chat.invoke(messages)
        response_text = response.content
        
        response_text = response_text.replace("\n", " ").strip()
        
        return response_text, docs
    except Exception as e:
        # Raise a custom error if the LLM call or chain execution fails
        raise LLMGenerationError(f"Error during LLM generation: {e}")
