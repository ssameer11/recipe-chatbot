"""
services/data_loader.py — Load and prepare recipe data from CSV.

Each recipe is split into 3 named sections:
  Section 1 — overview     : what is this recipe?
  Section 2 — ingredients  : what do I need?
  Section 3 — instructions : how do I make it?

Recipe name is repeated in every section so every vector
knows which recipe it belongs to.
"""

import os
from typing import List

import pandas as pd
from langchain_core.documents import Document

from app.config import settings

def load_recipes(
    csv_path   : str = None,
    max_recipes: int = None,
) -> List[Document]:
    """
    Load recipes from CSV and split each into 3 named section Documents.

    Args:
        csv_path:    path to CSV file (defaults to settings.CSV_PATH)
        max_recipes: limit number of recipes (defaults to settings.MAX_RECIPES)

    Returns:
        List of Document objects — 3 per recipe
    """
    csv_path    = csv_path    or settings.CSV_PATH
    max_recipes = max_recipes or settings.MAX_RECIPES

    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"CSV not found: {csv_path}\n"
            f"Update CSV_PATH in .env or pass csv_path directly."
        )

    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()
    df = df.head(max_recipes)
    print(f"📊 Loaded {len(df)} recipes from {csv_path}")

    section_docs = []

    for _, row in df.iterrows():

        def get(col: str) -> str:
            """Safely read a column value — empty string if missing or NaN."""
            val = row.get(col, "")
            return "" if pd.isna(val) else str(val).strip()

        name         = get("TranslatedRecipeName")  or "Unknown Recipe"
        cuisine      = get("Cuisine")               or "Unknown"
        time_mins    = get("TotalTimeInMins")
        ingredients  = get("TranslatedIngredients")
        instructions = get("TranslatedInstructions")
        cleaned      = get("Cleaned-Ingredients")
        ing_count    = get("Ingredient-count")
        url          = get("URL")

        # Same metadata for all 3 sections of this recipe
        metadata = {
            "recipe_name": name,
            "cuisine"    : cuisine,
            "time"       : time_mins,
            "url"        : url,
        }

        # Section 1 — overview
        section_1 = (
            f"Recipe: {name}\n"
            f"Cuisine: {cuisine}\n"
            f"Cooking Time: {time_mins} minutes\n"
            f"Number of Ingredients: {ing_count}\n"
            f"Key Ingredients in {name}: {cleaned}"
        )

        # Section 2 — full ingredients
        section_2 = (
            f"Recipe: {name}\n"
            f"Cuisine: {cuisine}\n"
            f"Full ingredients list for {name}:\n"
            f"{ingredients}"
        )

        # Section 3 — instructions
        section_3 = (
            f"Recipe: {name}\n"
            f"Cuisine: {cuisine}\n"
            f"Step by step instructions for {name}:\n"
            f"{instructions}\n\n"
            f"Source: {url}"
        )

        for section_text in [section_1, section_2, section_3]:
            section_docs.append(
                Document(page_content=section_text, metadata=metadata)
            )

    print(f"✅ Created {len(section_docs)} sections ({len(section_docs) // 3} recipes × 3)")
    return section_docs
