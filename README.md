# LexIndia

Retrieval-based question answering over the **Constitution of India** (all live Articles) and landmark **Supreme Court of India** judgments. Built with FastAPI, React + Vite, ChromaDB (local `all-MiniLM-L6-v2` ONNX embeddings), and Groq.

> **Disclaimer:** LexIndia is an automated legal research demo, not formal legal advice.

## Quickstart (4 Commands)

First copy `.env.example` to `.env` and set your free-tier `GROQ_API_KEY` from [console.groq.com/keys](https://console.groq.com/keys) (keys start with `gsk_`).

1. **Install dependencies:**
   ```bash
   python3 -m venv .venv && .venv/bin/python -m pip install -r requirements.txt && npm --prefix frontend install
   ```
2. **Ingest the legal corpus:**
   ```bash
   .venv/bin/python -m backend.ingest
   ```
3. **Run the backend:**
   ```bash
   .venv/bin/uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
   ```
4. **Run the frontend:**
   ```bash
   npm --prefix frontend run dev
   ```

Open `http://localhost:5173`. Set `VITE_API_BASE` in `frontend/.env` if your backend runs on a different URL.

## Configuration

All defaults live in a single place: [`backend/config.py`](backend/config.py).

| Variable | Default | Notes |
| --- | --- | --- |
| `GROQ_API_KEY` | *(required)* | App fails loudly at startup if missing. Never commit `.env`. |
| `GROQ_MODEL` | `qwen/qwen3.8-27b` | Primary model (defined once in `backend/config.py`). |
| `GROQ_FALLBACK_MODEL` | `openai/gpt-oss-120b` | Used only if primary returns `model_not_found`. |
| `TOP_K` | `4` | Number of context passages returned per query. |
| `GROQ_MAX_TOKENS` | `512` | Max generated tokens per streamed answer. |
| `ANSWER_CACHE_MAX` | `50` | In-memory LRU cache capacity for normalized questions. |
| `PREWARM_CACHE` | `true` | Pre-warms 10 demo questions into cache at startup. |
| `MAX_DISTANCE` | `1.2` | Single relevance gate threshold in `backend/config.py`. |
| `MAX_CHUNKS_PER_SOURCE` | `2` | Caps how many chunks any single judgment or article contributes to top-k. |
| `MAX_QUESTION_CHARS` | `500` | Input validation limit for `POST /ask`. |
| `FRONTEND_ORIGIN` | `http://localhost:5173` | Allowed CORS origin. |

### Why `MAX_DISTANCE = 1.2`?

Measured against the ChromaDB index with `all-MiniLM-L6-v2` L2 distances:
- Valid constitutional and doctrine queries scored `0.540` to `1.102` (e.g., *Right to privacy* = `0.540`, *Article 32* = `0.737`, *basic structure* = `1.043`, *Article 356* = `1.095`, *Article 226* = `1.102`).
- Off-topic queries scored above `1.2` (e.g., *Who won the 2011 Cricket World Cup?* = `1.385`).

Setting `MAX_DISTANCE = 1.2` lets legitimate legal queries pass while refusing off-topic questions before calling Groq.

## Corpus & Manifest

Every source document and its origin URL is listed in [`data/manifest.json`](data/manifest.json):
- `data/constitution.pdf` — 450 live Articles (verified by canary assertions including Articles `14, 19, 21, 32, 226, 334, 338, 356, 368, 370`)
- `data/judgements/` — Landmark Supreme Court judgments covering Article 21 (*A.K. Gopalan*, *Maneka Gandhi*, *K.S. Puttaswamy*), Article 19 (*Shreya Singhal*, *Anuradha Bhasin*), Basic Structure (*Kesavananda Bharati*, *Indira Nehru Gandhi v. Raj Narain*, *Minerva Mills*), Article 356 (*S.R. Bommai*), Reservations (*Indra Sawhney*), and Equality/Privacy (*Navtej Singh Johar*).

## Tests

```bash
.venv/bin/pytest backend/test_ask.py -v
```

For the Playwright invalid-citation UI test (saves screenshot to `test_results/invalid_citation_ui.png`):

```bash
.venv/bin/pip install playwright && .venv/bin/python -m playwright install chromium
.venv/bin/pytest backend/test_invalid_citation_ui.py -v
```

## Docker

```bash
docker build -t lexindia .
docker run --rm -p 8000:8000 --env-file .env lexindia
```

Health check: `GET /health` returns HTTP `200` when ready and HTTP `503` when degraded (missing `GROQ_API_KEY`, missing/empty ChromaDB index).

## License

MIT — see [`LICENSE`](LICENSE).
