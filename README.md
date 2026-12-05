# Coding Club Agentic RAG Assistant

An end-to-end Agentic RAG assistant built with **FastAPI**, **LangChain**, **LangGraph**, **Chroma**, **Tavily**, **NVIDIA NIM**, and **Google Gemini**.

## Project Structure

```text
.
├── club_docs/          # Place your .md and .pdf club documents here
├── ingest.py           # Loads, splits, embeds, and persists docs to ./chroma_db
├── tools.py            # search_club_knowledge (Chroma + NVIDIARerank) & Tavily web search
├── agent.py            # LangGraph StateGraph supporting NVIDIA NIM & Google Gemini
├── main.py             # FastAPI app with CORS, GET /models, and SSE POST /chat/stream
├── requirements.txt    # Python dependencies
├── .env.example        # Environment variable template
└── README.md
```

## Setup

1. **Create and activate a virtual environment**

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

2. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

3. **Configure environment variables**

   ```bash
   cp .env.example .env
   ```

   Edit `.env` and add your API keys:
   - `NVIDIA_API_KEY` from [NVIDIA Build](https://build.nvidia.com/) (used for embeddings, reranking, and Nemotron LLM)
   - `GOOGLE_API_KEY` from [Google AI Studio](https://aistudio.google.com/apikey) (used when switching to Gemini)
   - `TAVILY_API_KEY` from [Tavily](https://tavily.com/) (optional — enables live web search)
   - `DEFAULT_PROVIDER` (`nvidia` or `gemini`, defaults to `nvidia`)

## Ingest Club Documents

1. Add one or more `.md` or `.pdf` files into `./club_docs/`.
2. Run the ingestion script:

   ```bash
   python ingest.py
   ```

   This splits documents (`chunk_size=1000`, `chunk_overlap=150`), generates embeddings with `nvidia/nv-embedqa-e5-v5`, and persists them to `./chroma_db`.

## Run the Server

Start the FastAPI server with Uvicorn:

```bash
uvicorn main:app --reload --port 8000
```

Open `http://127.0.0.1:8000/` in your browser to preview the **floatable bot icon** demo.

## Embed on Your Coding Club Website

Add this single `<script>` tag before `</body>` on any page of your coding club website (replace `http://127.0.0.1:8000` with your deployed backend URL):

```html
<script src="http://127.0.0.1:8000/static/widget.js" data-api-url="http://127.0.0.1:8000"></script>
```

It renders a Shadow-DOM isolated floating bot button in the bottom-right corner with streaming responses, conversation memory, and a model switcher between **NVIDIA Nemotron** and **Google Gemini**.

## Switching Between NVIDIA Nemotron and Google Gemini

Users can switch models **per request** on `POST /chat/stream` while keeping the same `session_id` (conversation history is shared across providers):

- **Check available models:**

  ```bash
  curl http://127.0.0.1:8000/models
  ```

- **Use NVIDIA Nemotron (`nvidia/nemotron-3-ultra-550b-a55b`):**

  ```bash
  curl -N -X POST "http://127.0.0.1:8000/chat/stream" \
    -H "Content-Type: application/json" \
    -d '{"message": "When are coding club meetings?", "session_id": "demo-session-1", "provider": "nvidia"}'
  ```

- **Switch to Google Gemini (`gemini-3.5-flash-lite` by default, or pass `"model": ...`):**

  ```bash
  curl -N -X POST "http://127.0.0.1:8000/chat/stream" \
    -H "Content-Type: application/json" \
    -d '{"message": "Summarize that in 2 bullet points.", "session_id": "demo-session-1", "provider": "gemini"}'
  ```

Each streamed token is emitted as an SSE event (`data: {"token": "..."}\n\n`), ending with `data: [DONE]\n\n`.

## Swapping the Checkpointer

`agent.py` compiles the graph with `MemorySaver` by default via `create_checkpointer()`. To persist conversation memory across server restarts, pass a `SqliteSaver` or `PostgresSaver` instance into `build_agent(checkpointer=...)` or update `create_checkpointer()`.
