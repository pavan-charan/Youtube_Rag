from langchain_community.vectorstores import FAISS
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
    """Performs similarity search and runs the LLM chain with token/size safeguards."""
    print(f"🔍 Searching for relevant context (k={k})...")
    logger.info(f"Searching for relevant context with k={k}")

    # Helper to build bounded context string
    def build_context(documents, max_chars: int = 9000) -> str:
        parts = []
        current = 0
        for d in documents:
            text = d.page_content
            if current + len(text) > max_chars:
                remaining = max_chars - current
                if remaining > 0:
                    parts.append(text[:remaining])
                    current += remaining
                break
            parts.append(text)
            current += len(text)
        return " ".join(parts)

    # Shorter, tighter system prompt to reduce tokens
    template = (
        "You analyze YouTube transcripts and answer questions strictly from the provided context. "
        "Cite relevant details when useful. If context is insufficient, say so briefly.\n\n"
        "Context: {docs}"
    )

    system_message_prompt = SystemMessagePromptTemplate.from_template(template)
    human_template = "Question: {question}"
    human_message_prompt = HumanMessagePromptTemplate.from_template(human_template)
    chat_prompt = ChatPromptTemplate.from_messages([system_message_prompt, human_message_prompt])

    # Progressive fallback on context size (reduce k, then reduce char cap)
    k_values = [k, max(1, k - 2), 3, 2, 1]
    char_caps = [9000, 7000, 5000, 3000, 1500]

    last_error = None
    for k_try in k_values:
        try:
            docs = db.similarity_search(query, k=k_try)
            print(f"📚 Retrieved {len(docs)} relevant chunks (k={k_try})")
            logger.info(f"Retrieved {len(docs)} relevant chunks (k={k_try})")

            for cap in char_caps:
                try:
                    docs_page_content = build_context(docs, max_chars=cap)
                    print(f"🧩 Using context up to {cap} chars")
                    messages = chat_prompt.format_messages(question=query, docs=docs_page_content)
                    print("🤖 Generating response with LLM...")
                    logger.info("Generating response with LLM")
                    response = chat.invoke(messages)
                    response_text = response.content.replace("\n", " ").strip()
                    print(f"✅ Generated response ({len(response_text)} characters)")
                    logger.info(f"Generated response with {len(response_text)} characters")
                    return response_text, docs
                except Exception as inner_e:
                    error_text = str(inner_e)
                    last_error = inner_e
                    # If it's a token/request-too-large or rate-limit size error, retry with smaller context
                    if (
                        "Request too large" in error_text
                        or "rate_limit_exceeded" in error_text
                        or "tokens per minute" in error_text
                        or "413" in error_text
                    ):
                        print(f"⚠️ LLM size error at cap {cap}, reducing and retrying...")
                        continue
                    else:
                        raise
        except Exception as outer_e:
            last_error = outer_e
            print(f"⚠️ Retrieval or LLM error with k={k_try}: {outer_e}")
            continue

    # If all retries exhausted
    print(f"❌ Error during LLM generation after retries: {last_error}")
    logger.error(f"Error during LLM generation after retries: {last_error}")
    raise LLMGenerationError(f"Error during LLM generation: {last_error}")
