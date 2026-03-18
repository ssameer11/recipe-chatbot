"""
state.py — Application state container.

Holds all initialized services as a singleton.
Initialized once at startup — not on every request.

Why this pattern:
  Loading embedding model, connecting to Pinecone, connecting to Groq
  all take several seconds. Doing this on every request would be too slow.
  FastAPI lifespan initializes everything once when the server starts.
"""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class AppState:
    """
    Holds all initialized services.
    Set during startup, read on every request.
    """
    embedding_model : Optional[object] = None
    vector_store    : Optional[object] = None
    retriever       : Optional[object] = None
    llm             : Optional[object] = None
    llm_with_tools  : Optional[object] = None
    rewrite_chain   : Optional[object] = None
    tool_map        : dict             = field(default_factory=dict)
    is_ready        : bool             = False


# Single instance shared across all requests
app_state = AppState()
