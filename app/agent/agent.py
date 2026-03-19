"""
agent/agent.py — Manual agent loop.
"""

import logging
from langchain_core.messages import ToolMessage
from app.state import app_state

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a helpful Indian recipe assistant with access to
both a recipe database and web search.

You have tools to:
- Search the recipe database for specific recipes
- Search and save a recipe in one operation
- Save a specific named recipe to favourites
- Show saved favourite recipes
- Remove a recipe from favourites
- Search the web for trending recipes and current food information

Tool selection guide:
- Specific recipe question ("how do I make X") → smart_recipe_search
- Find and save → search_and_save_recipe
- Trending/latest/popular/web questions → web_search_recipes
- Favourites management → appropriate favourites tool

Always extract session_id from input: [session_id: VALUE]
When showing favourites display the complete list as returned by the tool.
"""

def run_agent(
    question  : str,
    session_id: str,
    verbose   : bool = False,
) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": f"[session_id: {session_id}]\n{question}"},
    ]

    logger.info(f"[{session_id}] Question: {question}")

    for iteration in range(5):
        response = app_state.llm_with_tools.invoke(messages)

        if not response.tool_calls:
            logger.info(f"[{session_id}] Final answer generated")
            return response.content

        messages.append(response)

        for tool_call in response.tool_calls:
            tool_name = tool_call["name"]
            tool_args = tool_call["args"]

            logger.info(f"[{session_id}] → Tool: {tool_name}({tool_args})")

            # Use app_state.tool_map — populated during startup
            if tool_name in app_state.tool_map:
                try:
                    result = app_state.tool_map[tool_name].invoke(tool_args)
                except Exception as e:
                    result = f"Tool error: {str(e)}"
                    logger.error(f"[{session_id}] Tool error in {tool_name}: {e}")
            else:
                result = f"Unknown tool: {tool_name}"
                logger.warning(f"[{session_id}] Unknown tool requested: {tool_name}")

            logger.info(f"[{session_id}] ← Result: {str(result)[:150]}")

            messages.append(ToolMessage(
                content      = str(result),
                tool_call_id = tool_call["id"],
            ))

    logger.warning(f"[{session_id}] Max iterations reached")
    return "Sorry, I could not complete that request. Please try again."