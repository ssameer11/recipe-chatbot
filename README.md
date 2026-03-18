# 🍽️ Recipe Chatbot API

Indian recipe assistant with production-grade RAG architecture,
MCP tool calling, and persistent session management.

## Stack

| Layer | Tool | Where |
|-------|------|-------|
| Embeddings | HuggingFace all-MiniLM-L6-v2 | Local |
| Vector DB | Pinecone | Cloud (free tier) |
| LLM | Groq llama-3.3-70b-versatile | Cloud (free) |
| Chat History | Redis (Memurai on Windows) | Local |
| Favourites | Redis Hash | Local |
| API | FastAPI | Local / deployable |

## Project structure

```
recipe-chatbot/
├── app/
│   ├── config.py              ← all settings from environment variables
│   ├── state.py               ← singleton app state (initialized once)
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
├── tests/
│   └── test_api.py            ← API endpoint tests
├── data/
│   └── Cleaned_Indian_Food_Dataset.csv
├── .env.template              ← copy to .env and fill in keys
├── .gitignore
├── requirements.txt
└── README.md
```

## Setup

### 1. Prerequisites

- Python 3.10+
- [Memurai](https://www.memurai.com/get-started) running on Windows (Redis)
- Free [Groq API key](https://console.groq.com)
- Free [Pinecone account](https://app.pinecone.io)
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
```

### 4. Add dataset

Place `Cleaned_Indian_Food_Dataset.csv` in the `data/` folder.

### 5. Start Memurai

Start Memurai from the Windows Start Menu.
Verify it is running:
```bash
redis-cli ping
# should return: PONG
```

### 6. Run the API

```bash
uvicorn app.api.main:app --host 0.0.0.0 --port 8000 --reload
```

The `--reload` flag restarts the server on code changes (development only).

On first run the server will:
- Load recipes from CSV
- Download the embedding model (~80MB, cached after first run)
- Upload recipe sections to Pinecone (skips existing ones)
- Connect to Groq
- Start accepting requests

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

### List favourites
```
GET /favourites/{session_id}
```

### Remove favourite
```
DELETE /favourites/{session_id}/{recipe_name}
```

### Clear chat history
```
DELETE /session/{session_id}
```

## Testing with curl

```bash
# Health check
curl http://localhost:8000/health

# Ask a question
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"question": "How do I make Masala Karela?", "session_id": "alice"}'

# Follow-up question (uses Redis history)
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"question": "What can I serve it with?", "session_id": "alice"}'

# Search and save in one request
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"question": "Find a South Indian breakfast and save it", "session_id": "alice"}'

# Show favourites
curl http://localhost:8000/favourites/alice

# Remove a favourite
curl -X DELETE "http://localhost:8000/favourites/alice/Masala%20Karela%20Recipe"

# Clear session
curl -X DELETE http://localhost:8000/session/alice
```

## Testing with Swagger UI

Open http://localhost:8000/docs in your browser.
FastAPI generates an interactive API explorer automatically.

## Run tests

```bash
pytest tests/ -v
```

## Key design decisions

**3 named sections per recipe** — Recipe name repeated in every section
so every vector knows which recipe it belongs to. No section is ever
orphaned from its recipe.

**Self-contained MCP tools** — Each tool handles one complete user intent
internally. No tool depends on another tool's output. The LLM picks
freely without needing prompt constraints.

**History saved by API, not LLM** — `save_exchange()` is called in the
API layer after every turn. Not a tool the LLM decides to call.
This guarantees history is always saved.

**Redis Hash for favourites** — O(1) duplicate check, O(1) removal.
No full list scan needed.

**Single initialization** — All heavy resources (embedding model,
Pinecone, Groq) initialized once at startup via FastAPI lifespan.
Never re-initialized per request.
