"""
services/llm.py — LLM initialization and query rewriting.

Responsibilities:
- Connect to Groq LLM
- Query rewrite chain for follow-up question detection
- Recipe formatting helper
"""

from typing import List

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq

from app.config import settings
from app.services.session import get_history_messages


# ── LLM ──────────────────────────────────────────────────────────────────────

def load_llm() -> ChatGroq:
    """
    Connect to Groq LLM.
    temperature=0 for deterministic tool calling.
    """
    print(f"⏳ Connecting to Groq ({settings.LLM_MODEL})...")
    llm = ChatGroq(
        model       = settings.LLM_MODEL,
        temperature = 0,
        max_tokens  = 1024,
        api_key     = settings.GROQ_API_KEY,
    )
    print("✅ Groq connected")
    return llm


# ── Query rewrite chain ───────────────────────────────────────────────────────

_REWRITE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """Given conversation history and a follow-up question, \
rewrite the follow-up into a standalone search query for a recipe database.
Return ONLY the rewritten query — no explanation, no extra words.

Examples:
History: user asked about Masala Karela
Follow-up: "What can I serve it with?"
Rewritten: What to serve with Masala Karela

History: user asked about Ragi Upma
Follow-up: "How long does it take?"
Rewritten: Cooking time for Ragi Upma"""),
    ("placeholder", "{history}"),
    ("human",       "{question}"),
])


def build_rewrite_chain(llm: ChatGroq):
    """Build the query rewrite chain."""
    return _REWRITE_PROMPT | llm | StrOutputParser()


def get_search_query(
    question     : str,
    session_id   : str,
    rewrite_chain,
) -> str:
    """
    Rewrite follow-up questions into standalone search queries.
    No history → use question directly (first message in session).
    Has history → rewrite using session history from Redis.
    """
    history = get_history_messages(session_id)
    if not history:
        return question
    return rewrite_chain.invoke({
        "question": question,
        "history" : history,
    }).strip()


# ── Recipe formatting ─────────────────────────────────────────────────────────

def format_recipes(docs: List[Document]) -> str:
    """Format retrieved complete recipes into one text block for the LLM."""
    return "\n\n".join(
        f"{'='*50}\nRECIPE {i+1}: {doc.metadata['recipe_name']}\n{'='*50}\n{doc.page_content}"
        for i, doc in enumerate(docs)
    )
