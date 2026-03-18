"""
services/vector_store.py — Pinecone vector database setup and retriever.

Responsibilities:
- Load embedding model
- Connect to Pinecone
- Upsert new sections (smart update — only new recipes)
- Expose UniqueRecipeRetriever
"""

import os
from typing import List

from pinecone import Pinecone
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore

from app.config import settings


# ── Embedding model ───────────────────────────────────────────────────────────

def load_embedding_model() -> HuggingFaceEmbeddings:
    """
    Load HuggingFace embedding model.
    Downloads ~80MB on first run, cached after that.
    Returns 384-dimensional vectors.
    """
    print(f"⏳ Loading embedding model on {settings.DEVICE.upper()}...")
    model = HuggingFaceEmbeddings(
        model_name    = settings.EMBEDDING_MODEL,
        model_kwargs  = {"device": settings.DEVICE},
        encode_kwargs = {"normalize_embeddings": True, "batch_size": 32},
    )
    print("✅ Embedding model ready")
    return model


# ── Pinecone helpers ──────────────────────────────────────────────────────────

def make_section_id(recipe_name: str, section_index: int) -> str:
    """
    Generate a stable unique ID for a section in Pinecone.
    Same recipe always gets same ID.
    Upsert with same ID = update, not duplicate.
    """
    safe_name = recipe_name.replace("/", "-").replace("#", "").strip()
    return f"{safe_name}_section_{section_index}"


def fetch_existing_ids(index, all_ids: List[str], batch_size: int = 100) -> set:
    """
    Fetch existing IDs from Pinecone in batches of 100 in order to prevent 414 URL Too large error.
    """
    existing_ids  = set()
    total_batches = (len(all_ids) - 1) // batch_size + 1

    for i in range(0, len(all_ids), batch_size):
        batch   = all_ids[i:i + batch_size]
        fetched = index.fetch(ids=batch)
        existing_ids.update(fetched.vectors.keys())
        print(f"   Checked batch {i // batch_size + 1}/{total_batches}", end="\r")

    print()
    return existing_ids


def build_vector_store(
    section_docs   : List[Document],
    embedding_model: HuggingFaceEmbeddings,
) -> PineconeVectorStore:
    """
    Connect to Pinecone and upsert only new recipe sections.

    Flow:
    1. Connect to Pinecone index
    2. Build expected section IDs
    3. Ask Pinecone which IDs already exist (batched)
    4. Embed missing sections locally with HuggingFace
    5. Upsert missing sections to Pinecone
    6. Return PineconeVectorStore ready for search
    """
    pc    = Pinecone(api_key=settings.PINECONE_API_KEY)
    index = pc.Index(settings.PINECONE_INDEX)

    stats = index.describe_index_stats()
    total = stats["total_vector_count"]
    print(f"📊 Pinecone '{settings.PINECONE_INDEX}' — {total} vectors")

    # Build expected ID for every section
    # section_index cycles 0,1,2,0,1,2... (3 sections per recipe)
    all_ids = [
        make_section_id(doc.metadata["recipe_name"], i % 3)
        for i, doc in enumerate(section_docs)
    ]

    if total == 0:
        new_sections = section_docs
        new_ids      = all_ids
        print(f"⏳ Index empty — upserting all {len(new_sections)} sections...")
    else:
        print("🔍 Checking which sections already exist...")
        existing_ids = fetch_existing_ids(index, all_ids)

        new_sections = []
        new_ids      = []
        for doc, id_ in zip(section_docs, all_ids):
            if id_ not in existing_ids:
                new_sections.append(doc)
                new_ids.append(id_)

        if len(new_sections) == 0:
            print("No new recipes — Pinecone is up to date!")
            return PineconeVectorStore(
                index            = index,
                embedding        = embedding_model,
                text_key         = "text",
                pinecone_api_key = settings.PINECONE_API_KEY,
            )

        print(f" {len(new_sections)} new sections — upserting...")

    # Embed locally → upsert to Pinecone in batches
    BATCH         = 32
    total_batches = (len(new_sections) - 1) // BATCH + 1

    for i in range(0, len(new_sections), BATCH):
        batch_docs = new_sections[i:i + BATCH]
        batch_ids  = new_ids[i:i + BATCH]
        texts      = [doc.page_content for doc in batch_docs]
        vectors    = embedding_model.embed_documents(texts)

        # Each record: (id, vector, metadata)
        # metadata must include "text" — PineconeVectorStore needs it for retrieval
        records = [
            (
                batch_ids[j],
                vectors[j],
                {**batch_docs[j].metadata, "text": texts[j]},
            )
            for j in range(len(batch_docs))
        ]
        index.upsert(vectors=records)
        print(f"   Batch {i // BATCH + 1}/{total_batches}", end="\r")

    print(f"\n✅ Upserted {len(new_sections)} sections to Pinecone")

    return PineconeVectorStore(
        index            = index,
        embedding        = embedding_model,
        text_key         = "text",
        pinecone_api_key = settings.PINECONE_API_KEY,
    )


# ── Unique Recipe Retriever ───────────────────────────────────────────────────

class UniqueRecipeRetriever(BaseRetriever):
    """
    Retriever that guarantees K unique complete recipes from Pinecone.

    Problem: Pinecone returns sections — multiple sections of the same
             recipe can appear in results.

    Solution:
    1. similarity_search → top FETCH_K sections
    2. Group sections by recipe_name from metadata
    3. Merge all sections of same recipe → one complete document
    4. Return top K unique complete recipes
    """
    vector_store: object
    k           : int = 3
    fetch_k     : int = 30

    def _get_relevant_documents(
        self,
        query      : str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
    ) -> List[Document]:
        raw_docs      = self.vector_store.similarity_search(query, k=self.fetch_k)
        recipe_groups = {}   # name → [section texts]
        recipe_meta   = []   # ordered list of metadata, one per unique recipe

        for doc in raw_docs:
            name = doc.metadata["recipe_name"]
            if name not in recipe_groups:
                recipe_groups[name] = []
                recipe_meta.append(doc.metadata)
            recipe_groups[name].append(doc.page_content)

        merged_docs = []
        for metadata in recipe_meta:
            merged_docs.append(Document(
                page_content = "\n\n".join(recipe_groups[metadata["recipe_name"]]),
                metadata     = metadata,
            ))
            if len(merged_docs) == self.k:
                break

        return merged_docs
