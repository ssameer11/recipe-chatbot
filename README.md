# 🍽️ Recipe Chatbot API

A conversational Indian recipe assistant built with production-grade RAG architecture.
Uses MCP tool calling so the LLM decides which operation to perform based on natural language input — recipe search, web search, follow-up questions, and favourites management — without any hardcoded if-else logic.
— allows asking general recipe questions which can be answered via web search.


Users can interact naturally:
- "How do I make Masala Karela?"
- "What can I serve it with?" ← follow-up, context inferred automatically from Redis history
- "What are the trending French recipes in 2026?" ← General question, context infered from web search
- "Find a South Indian breakfast and save it to my favourites" ← search and save in one command
- "Show me my favourites list"
- "Add Masala Karela to my favourites"

---

## Stack

| Layer | Tool | Where |
|-------|------|-------|
| Embeddings | HuggingFace all-MiniLM-L6-v2 | Local |
| Vector DB | Pinecone | Cloud (free tier) |
| LLM | Groq llama-3.3-70b-versatile | Cloud (free) |
| Chat History | Redis (Memurai on Windows) | Local |
| Web Search | Serper (Google Search API) | Cloud (free tier) |
| Favourites | Redis Hash | Local |
| API | FastAPI | Local / deployable |
| UI | Streamlit | Local |

---

## Project structure

```
recipe-chatbot/
├── app/
│   ├── config.py              ← all settings from environment variables
│   ├── state.py               ← singleton app state (initialized once at startup)
│   ├── api/
│   │   └── main.py            ← FastAPI endpoints + lifespan initialization
│   ├── agent/
│   │   └── agent.py           ← manual agent loop (LLM + tool execution)
│   ├── services/
│   │   ├── data_loader.py     ← load CSV → 3 named sections per recipe
│   │   ├── vector_store.py    ← Pinecone setup + UniqueRecipeRetriever
│   │   ├── llm.py             ← Groq LLM + query rewrite chain
│   │   └── session.py         ← Redis chat history + favourites
│   └── tools/
│       └── recipe_tools.py    ← MCP tool definitions
├── data/
│   └── Cleaned_Indian_Food_Dataset.csv
├── streamlit_app.py           ← Streamlit chat UI
├── .env.template              ← copy to .env and fill in keys
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Setup

### 1. Prerequisites

- Python 3.13.12
- [Memurai](https://www.memurai.com/get-started) running on Windows (Redis)
- Free [Groq API key](https://console.groq.com) — no credit card needed
- Free [Pinecone account](https://app.pinecone.io) — no credit card needed
  - Create index: name=`recipes`, dimensions=`384`, metric=`cosine`

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure environment

```bash
cp .env.template .env
```

Edit `.env` and fill in:
```
GROQ_API_KEY=your-groq-key
PINECONE_API_KEY=your-pinecone-key

# Optional — defaults shown
PINECONE_INDEX=recipes
REDIS_URL=redis://localhost:6379
MAX_RECIPES=100
```

### 4. Add dataset

Place `Cleaned_Indian_Food_Dataset.csv` in the `data/` folder.
Dataset available on Kaggle — for development purposes only.

### 5. Start Memurai

Start Memurai from the Windows Start Menu.

### 6. Run the API

```bash
uvicorn app.api.main:app --host 0.0.0.0 --port 8000 --reload
```

On first run the server will:
- Load recipes from CSV
- Download the embedding model (~80MB, cached after first run)
- Upload recipe sections to Pinecone (skips existing ones on subsequent runs)
- Connect to Groq
- Start accepting requests

### 7. Run the Streamlit UI (optional)

```bash
streamlit run streamlit_app.py
```

Opens at `http://localhost:8501`

---

## API endpoints

### Health check
```
GET /health
```

### Chat
```
POST /chat
Content-Type: application/json

{
  "question": "How do I make Masala Karela?",
  "session_id": "user_alice"
}
```

Response:
```json
{
  "answer": "Here is the Masala Karela recipe...",
  "session_id": "user_alice"
}
```

---

## Testing with curl

```bash
# Health check
curl http://localhost:8000/health

# Ask a question
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"question": "How do I make Masala Karela?", "session_id": "alice"}'

# Follow-up question — context inferred from Redis history
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"question": "What can I serve it with?", "session_id": "alice"}'

# Search and save in one request
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"question": "Find a South Indian breakfast and save it to my favourites", "session_id": "alice"}'

# Show favourites via chat
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"question": "Show my favourites", "session_id": "alice"}'
```

## Testing with Swagger UI

Open `http://localhost:8000/docs` — FastAPI generates an interactive API explorer automatically.

---

## Key architectural decisions

**3 named sections per recipe** — Each recipe is split into 3 focused sections: overview, ingredients, and instructions. The recipe name is repeated in every section so no chunk is ever orphaned from its recipe. This ensures all 3 sections are retrieved together for any recipe query, giving the LLM complete context every time.

**Incremental Pinecone updates** — On startup the system checks which recipe sections already exist in Pinecone using stable section IDs and only upserts new ones. Pinecone is the source of truth — no local tracker file needed. For development only the first 100 recipes are loaded, this can be increased based on system capacity.

**Self-contained MCP tools** — Each tool handles one complete user intent internally with no dependency on another tool's output. `search_and_save_recipe` handles both finding and saving internally in one operation. This means the LLM picks freely based on user intent without needing prompt constraints to manage tool call sequences.

**History saved by API, not LLM** — `save_exchange()` is called in the API layer after every turn, not exposed as a tool. This guarantees conversation history is always persisted regardless of what the LLM decides to do.

**Follow-up question detection** — Before every retrieval call the system checks Redis for existing conversation history. If history exists the question is rewritten into a standalone search query using the LLM before hitting Pinecone. This means "What can I serve it with?" correctly resolves to "What to serve with Masala Karela" without the user having to repeat the recipe name.

**Redis Hash for favourites** — Utilized Redis for O(1) constant time retrieval in order to improve performance and response time.

**Single initialization** — All heavy resources (embedding model, Pinecone connection, Groq connection) are initialized once at startup via FastAPI lifespan and stored in a shared app state singleton. Never re-initialized per request.