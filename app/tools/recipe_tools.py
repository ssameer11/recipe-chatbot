"""
tools/recipe_tools.py — MCP Tool definitions.

Design principle: each tool = one complete user intent.
No tool depends on another tool's output.
LLM picks the right tool from the docstring description.

Tools:
  smart_recipe_search     → user only wants to find a recipe
  search_and_save_recipe  → user wants to find AND save in one request
  save_favourite_recipe   → user names a specific recipe to save
  get_favourite_recipes   → user wants to see their saved recipes
  remove_favourite_recipe → user wants to remove a saved recipe

Note: save_conversation is intentionally NOT a tool.
      History is always saved by the API layer — not left to LLM.
"""

from langchain_core.tools import tool
from langchain_community.utilities import GoogleSerperAPIWrapper
from app.config import settings
from app.services.session import (
    save_favourite,
    get_favourites,
    remove_favourite,
)

# app/tools/recipe_tools.py — add this tool to build_tools()

@tool
def web_search_recipes(query: str) -> str:
    """
    Search the web for current recipe information, food trends,
    and general cooking knowledge not in the recipe database.

    Use this tool when the user asks about:
    - Trending recipes or food trends
    - Latest popular dishes
    - General cooking questions not specific to stored recipes
    - 'What is trending', 'popular recipes', 'latest food trends'
    - Any question that needs current or general web information

    Do NOT use for specific recipe instructions — use smart_recipe_search instead.
    """
    import os
    from langchain_community.utilities import GoogleSerperAPIWrapper

    os.environ["SERPER_API_KEY"] = settings.SERPER_API_KEY

    try:
        search  = GoogleSerperAPIWrapper()
        results = search.run(query)
        return f"Web search results for '{query}':\n\n{results}"
    except Exception as e:
        return f"Web search failed: {str(e)}"

def build_tools(retriever, rewrite_chain):
    """
    Build all tools with injected dependencies.

    Why factory function instead of global tools:
      Tools need retriever and rewrite_chain which are initialized
      at startup. Using a factory avoids circular imports and ensures
      tools always have initialized dependencies.
    """

    @tool
    def smart_recipe_search(question: str, session_id: str) -> str:
        """
        Search the recipe database and return relevant complete recipes.

        Use this tool when the user ONLY wants to:
        - Find how to make a recipe
        - Get ingredients for a dish
        - Get cooking instructions
        - Ask a follow-up about a previously discussed recipe
        - Get serving suggestions or variations

        This tool handles follow-up questions automatically.
        Do NOT use when user also wants to save the recipe.
        """
        from app.services.llm import get_search_query, format_recipes
        search_query   = get_search_query(question, session_id, rewrite_chain)
        retrieved_docs = retriever.invoke(search_query)
        return format_recipes(retrieved_docs)


    @tool
    def search_and_save_recipe(question: str, session_id: str) -> str:
        """
        Search for a recipe AND save the top result to favourites in one operation.

        Use this tool when user wants to BOTH find AND save in the same message:
        - 'Find me a karela recipe and save it'
        - 'Get a breakfast recipe and add to favourites'
        - 'Search for chicken curry and bookmark it'

        Returns the full recipe AND confirms it was saved.
        Only saves the FIRST (most relevant) recipe found.
        """
        from app.services.llm import get_search_query, format_recipes
        search_query   = get_search_query(question, session_id, rewrite_chain)
        retrieved_docs = retriever.invoke(search_query)

        if not retrieved_docs:
            return "No recipes found for your query."

        first    = retrieved_docs[0]
        name     = first.metadata["recipe_name"]
        saved    = save_favourite(session_id, name, first.metadata)
        save_msg = f"\n\n✅ '{name}' saved to your favourites!" if saved \
                   else f"\n\n'{name}' is already in your favourites."

        return format_recipes(retrieved_docs) + save_msg


    @tool
    def save_favourite_recipe(session_id: str, recipe_name: str) -> str:
        """
        Save a SPECIFIC named recipe to the user's favourites.

        Use this tool when the user names a specific recipe to save:
        - 'Save Masala Karela to my favourites'
        - 'Bookmark the Ragi Upma recipe'
        - 'Add Palak Paneer to my saved recipes'

        Do NOT use when user wants to search first — use search_and_save_recipe.
        """
        # Search Pinecone to get accurate metadata for the recipe
        # Use partial name matching — user may not use exact stored name
        metadata = {}
        try:
            docs = retriever.invoke(recipe_name)
            for doc in docs:
                stored_name = doc.metadata.get("recipe_name", "").lower()
                input_name  = recipe_name.lower()
                if input_name in stored_name or stored_name in input_name:
                    metadata    = doc.metadata
                    recipe_name = doc.metadata["recipe_name"]  # use exact stored name
                    break
        except Exception:
            pass

        saved = save_favourite(session_id, recipe_name, metadata)
        if saved:
            return f"✅ '{recipe_name}' saved to your favourites!"
        else:
            return f"'{recipe_name}' is already in your favourites."


    @tool
    def get_favourite_recipes(session_id: str) -> str:
        """
        Show all recipes saved in the user's favourites list.

        Use this tool when the user asks:
        - 'Show my favourites'
        - 'What have I saved'
        - 'List my saved recipes'
        - 'What are my favourite recipes'
        """
        favourites = get_favourites(session_id)

        if not favourites:
            return "You have no saved favourites yet. Find a recipe and ask me to save it!"

        lines = [f"⭐ Your saved recipes ({len(favourites)}):"]
        for i, fav in enumerate(favourites, 1):
            name    = fav.get("recipe_name", "?")
            cuisine = fav.get("cuisine",     "")
            time_m  = fav.get("time",        "")
            saved   = fav.get("saved_at",    "")
            url     = fav.get("url",         "")
            lines.append(f"  {i}. {name} ({cuisine}, {time_m} mins) — saved {saved}")
            if url and url != "nan":
                lines.append(f"     🔗 {url}")

        return "\n".join(lines)


    @tool
    def remove_favourite_recipe(session_id: str, recipe_name: str) -> str:
        """
        Remove a recipe from the user's favourites list.

        Use this tool when the user asks to:
        - 'Remove X from my favourites'
        - 'Unsave X'
        - 'Delete X from my saved recipes'
        """
        removed = remove_favourite(session_id, recipe_name)
        if removed:
            return f"✅ '{recipe_name}' removed from your favourites."
        else:
            return f"'{recipe_name}' was not found in your favourites."


    all_tools = [
        smart_recipe_search,
        search_and_save_recipe,
        save_favourite_recipe,
        get_favourite_recipes,
        remove_favourite_recipe,
        web_search_recipes
    ]

    tool_map = {t.name: t for t in all_tools}

    return all_tools, tool_map
