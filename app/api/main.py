"""
api/main.py — FastAPI application.

Endpoints:
  POST /chat                          → ask the chatbot
  GET  /favourites/{session_id}       → list saved recipes
  DELETE /favourites/{session_id}/{recipe_name} → remove a favourite
  DELETE /session/{session_id}        → clear chat history
  GET  /health                        → health check

Lifespan:
  All heavy initialization (embedding model, Pinecone, Groq)
  happens once at startup — not on every request.
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from app.agent.agent import run_agent
from app.config import settings
from app.services.data_loader import load_recipes
from app.services.llm import build_rewrite_chain, format_recipes, load_llm
from app.services.session import (
    clear_session,
    get_favourites,
    remove_favourite,
    save_exchange,
)
from app.services.vector_store import (
    UniqueRecipeRetriever,
    build_vector_store,
    load_embedding_model,
)
from app.state import app_state
from app.tools.recipe_tools import build_tools
import logging

logging.basicConfig(
    level  = logging.INFO,
    format = "%(asctime)s | %(levelname)s | %(message)s",
)

# ── Lifespan ──────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Initialize all services once at startup.
    This runs before the first request is handled.

    Order matters:
    1. Load data
    2. Load embedding model
    3. Build vector store (Pinecone)
    4. Build retriever
    5. Load LLM (Groq)
    6. Build rewrite chain
    7. Build tools
    8. Bind tools to LLM
    """
    print("\n Starting Recipe Chatbot API...")
    print("=" * 50)

    # Step 1 — Load recipe data
    section_docs = load_recipes()

    # Step 2 — Load embedding model
    app_state.embedding_model = load_embedding_model()

    # Step 3 — Build vector store (Pinecone)
    app_state.vector_store = build_vector_store(
        section_docs,
        app_state.embedding_model,
    )

    # Step 4 — Build retriever
    app_state.retriever = UniqueRecipeRetriever(
        vector_store = app_state.vector_store,
        k            = settings.TOP_K,
        fetch_k      = settings.FETCH_K,
    )

    # Step 5 — Load LLM
    app_state.llm = load_llm()

    # Step 6 — Build rewrite chain
    app_state.rewrite_chain = build_rewrite_chain(app_state.llm)

    # Step 7 — Build tools with injected dependencies
    all_tools, app_state.tool_map = build_tools(
        app_state.retriever,
        app_state.rewrite_chain,
    )

    # Step 8 — Bind tools to LLM
    # LLM now knows what tools are available and their descriptions
    app_state.llm_with_tools = app_state.llm.bind_tools(all_tools)

    app_state.is_ready = True
    print("=" * 50)
    print("✅ Recipe Chatbot API ready!")
    print(f"   Model    : {settings.LLM_MODEL}")
    print(f"   Pinecone : {settings.PINECONE_INDEX}")
    print(f"   Redis    : {settings.REDIS_URL}")
    print(f"   Tools    : {list(app_state.tool_map.keys())}")
    print("=" * 50)

    yield  # server runs here

    # Cleanup on shutdown (if needed)
    print("\n👋 Shutting down...")


# ── FastAPI app ───────────────────────────────────────────────────────────────

app = FastAPI(
    title       = "Recipe Chatbot API",
    description = "Indian recipe assistant with MCP tool calling, Pinecone, and Redis",
    version     = "1.0.0",
    lifespan    = lifespan,
)

# Allow all origins for development
# In production restrict to your frontend domain
app.add_middleware(
    CORSMiddleware,
    allow_origins     = ["*"],
    allow_methods     = ["*"],
    allow_headers     = ["*"],
)


# ── Request / Response models ─────────────────────────────────────────────────

class ChatRequest(BaseModel):
    question  : str
    session_id: str = "default"

    class Config:
        json_schema_extra = {
            "example": {
                "question"  : "How do I make Masala Karela?",
                "session_id": "user_alice",
            }
        }


class ChatResponse(BaseModel):
    answer    : str
    session_id: str


class FavouriteItem(BaseModel):
    recipe_name: str
    cuisine    : str
    time       : str
    url        : str
    saved_at   : str


class FavouritesResponse(BaseModel):
    session_id : str
    favourites : list[FavouriteItem]
    count      : int


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health")
def health_check():
    """
    Health check endpoint.
    Returns 200 if all services are initialized and ready.
    Returns 503 if still initializing.
    """
    if not app_state.is_ready:
        raise HTTPException(status_code=503, detail="Service initializing")
    return {
        "status" : "healthy",
        "model"  : settings.LLM_MODEL,
        "index"  : settings.PINECONE_INDEX,
    }


@app.post("/chat", response_model=ChatResponse)
def chat_endpoint(request: ChatRequest) -> ChatResponse:
    """
    Ask the recipe chatbot a question.

    The LLM decides which tool to call based on the question:
    - Recipe questions → smart_recipe_search
    - Find + save     → search_and_save_recipe
    - Save named      → save_favourite_recipe
    - Show favourites → get_favourite_recipes
    - Remove favourite→ remove_favourite_recipe

    History is automatically loaded from Redis and saved after every turn.
    """
    if not app_state.is_ready:
        raise HTTPException(status_code=503, detail="Service initializing")

    try:
        answer = run_agent(request.question, request.session_id)
        # Save exchange to Redis — always done here, not by the LLM
        save_exchange(request.session_id, request.question, answer)
        return ChatResponse(answer=answer, session_id=request.session_id)

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/favourites/{session_id}", response_model=FavouritesResponse)
def list_favourites(session_id: str) -> FavouritesResponse:
    """List all saved favourite recipes for a session."""
    favourites = get_favourites(session_id)
    return FavouritesResponse(
        session_id = session_id,
        favourites = favourites,
        count      = len(favourites),
    )


@app.delete("/favourites/{session_id}/{recipe_name}")
def delete_favourite(session_id: str, recipe_name: str):
    """Remove a recipe from favourites."""
    removed = remove_favourite(session_id, recipe_name)
    if not removed:
        raise HTTPException(
            status_code = 404,
            detail      = f"'{recipe_name}' not found in favourites for session '{session_id}'",
        )
    return {"message": f"'{recipe_name}' removed from favourites"}


@app.delete("/session/{session_id}")
def clear_session_endpoint(session_id: str):
    """Clear all chat history for a session."""
    clear_session(session_id)
    return {"message": f"Session '{session_id}' cleared"}
