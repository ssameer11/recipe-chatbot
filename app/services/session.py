"""
services/session.py — Redis-backed chat history and favourites.

Two separate Redis namespaces:
  message_store:{session_id}  → chat history  (LangChain managed)
  favourites:{session_id}     → saved recipes  (custom Redis Hash)

To switch to AWS ElastiCache in production:
  Change REDIS_URL in .env only — no code changes needed.
"""

import json
import time
from typing import List, Optional

import redis as redis_lib
from langchain_community.chat_message_histories import RedisChatMessageHistory
from langchain_core.messages import HumanMessage, AIMessage

from app.config import settings


# ── Redis client ──────────────────────────────────────────────────────────────

def get_redis_client() -> redis_lib.Redis:
    """Get a raw Redis client. Used for favourites operations."""
    return redis_lib.Redis.from_url(settings.REDIS_URL, decode_responses=True)


# ── Chat history ──────────────────────────────────────────────────────────────

def get_session_history(session_id: str) -> RedisChatMessageHistory:
    """
    Get Redis-backed chat history for a session.
    Each session_id → separate Redis key → separate history.

    Production swap:
        Change REDIS_URL to AWS ElastiCache endpoint in .env
        No code changes needed.
    """
    return RedisChatMessageHistory(
        session_id = session_id,
        url        = settings.REDIS_URL,
        ttl        = settings.REDIS_SESSION_TTL,
    )


def get_history_messages(session_id: str) -> list:
    """
    Return last MAX_HISTORY messages for a session.
    Trimming prevents the prompt from growing too long.
    Returns list of HumanMessage and AIMessage objects.
    """
    messages = get_session_history(session_id).messages
    return messages[-settings.MAX_HISTORY:] if len(messages) > settings.MAX_HISTORY else messages


def save_exchange(session_id: str, question: str, answer: str) -> None:
    """
    Persist a question/answer pair to Redis.
    Called by the API layer after every turn — not by the LLM.
    """
    history = get_session_history(session_id)
    history.add_user_message(question)
    history.add_ai_message(answer)


def clear_session(session_id: str) -> None:
    """Clear all chat history for a session from Redis."""
    get_session_history(session_id).clear()


# ── Favourites (Redis Hash) ───────────────────────────────────────────────────
#
# Structure:
#   Key:   favourites:{session_id}
#   Type:  Redis Hash
#   Field: recipe_name  (exact stored name)
#   Value: JSON string  {cuisine, time, url, saved_at}
#
# Why Redis Hash over List:
#   O(1) duplicate check with HEXISTS
#   O(1) removal with HDEL
#   No scan needed for any operation

def save_favourite(
    session_id  : str,
    recipe_name : str,
    metadata    : dict,
) -> bool:
    """
    Save a recipe to favourites using Redis Hash.
    Returns True if saved, False if already exists.
    """
    r   = get_redis_client()
    key = f"favourites:{session_id}"

    # O(1) duplicate check
    if r.hexists(key, recipe_name):
        return False

    record = json.dumps({
        "cuisine" : metadata.get("cuisine", ""),
        "time"    : metadata.get("time",    ""),
        "url"     : metadata.get("url",     ""),
        "saved_at": time.strftime("%Y-%m-%d %H:%M"),
    })

    r.hset(key, recipe_name, record)   # O(1) save
    r.expire(key, settings.REDIS_FAV_TTL)
    return True


def get_favourites(session_id: str) -> List[dict]:
    """
    Load all saved favourites for a session.
    Returns list of dicts sorted newest first.
    """
    r   = get_redis_client()
    key = f"favourites:{session_id}"

    all_items = r.hgetall(key)   # {recipe_name: json_record, ...}
    results   = []

    for recipe_name, record_json in all_items.items():
        data               = json.loads(record_json)
        data["recipe_name"] = recipe_name
        results.append(data)

    return sorted(results, key=lambda x: x.get("saved_at", ""), reverse=True)


def remove_favourite(session_id: str, recipe_name: str) -> bool:
    """
    Remove a recipe from favourites.
    Returns True if removed, False if not found.
    """
    r   = get_redis_client()
    key = f"favourites:{session_id}"

    deleted = r.hdel(key, recipe_name)   # O(1) removal
    return deleted > 0


def get_favourite_names(session_id: str) -> set:
    """Return set of all saved recipe names. Used for quick lookup."""
    r   = get_redis_client()
    key = f"favourites:{session_id}"
    return set(r.hkeys(key))
