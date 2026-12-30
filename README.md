# LexIndia

**Live App:** [https://lexindia-erur.onrender.com](https://lexindia-erur.onrender.com)

> **Free-tier notice:** Everything in LexIndia currently runs on free tiers — Render free hosting (`0.1 CPU`, `512 MB RAM`, sleeps when idle) and Groq's free API tier (`100` requests/day, `8,000` tokens/minute) with local `all-MiniLM-L6-v2` ONNX embeddings. Cold starts and uncached queries may take extra time to load, and a daily quota guard (`80` LLM calls/day) refuses requests politely with `429` before hitting Groq's hard limit.

Retrieval-based question answering over the **Constitution of India** (`450` live Articles) and **11 landmark Supreme Court of India judgments** (`3,230` indexed chunks). Built with FastAPI, React + Vite, ChromaDB, local MiniLM embeddings, and Groq.

> **Disclaimer:** LexIndia is an automated legal research demo, not formal legal advice.

## The Problem & the Gap

Reading primary Indian constitutional law is hard for non-lawyers and students: the Constitution spans hundreds of amended articles, and key Supreme Court judgments run hundreds to over a thousand pages with multiple concurring and dissenting opinions.

General-purpose AI chatbots and naive RAG pipelines fail on this corpus in predictable ways:

- **Silent hallucinations and fake citations:** Fluent answers cite non-existent or wrong passage numbers with no way for the reader to verify the source text.
- **Outdated bare-act text presented as operative law:** Bare-act PDFs still print clauses later struck down by courts (for example, clauses `(4)` and `(5)` of Article 368, invalidated in *Minerva Mills Ltd. v. Union of India*).
- **One massive judgment crowding out everything else:** *Kesavananda Bharati* alone is `1,050` chunks (`485k+` words), so pure vector search lets it dominate top-k results—even when a user asks `"What is Article 32?"`.
- **Overstated holdings:** Separate or narrow-fact passages from multi-judge benches get flattened into blanket rules.
- **Unhelpful refusals or wasted calls:** Without a tuned relevance gate, off-topic questions either hallucinate or burn API quota.

## How LexIndia Solves It

- **Article & case pre-filtering:** Detects explicit article references (`Article 32`, `Art. 21A`, `Articles 14, 19 and 21`) and named corpus cases, querying Chroma metadata directly so the exact provision or cited judgment lands at the top instead of getting buried by vector noise. Non-existent articles (e.g., `Article 500`) are refused directly without calling the LLM.
- **Per-source diversity cap (`MAX_CHUNKS_PER_SOURCE=2`):** No single judgment or article can occupy all context slots, keeping long cases from monopolising answers.
- **Strict cite-or-refuse relevance gate (`MAX_DISTANCE=1.2`):** Off-topic queries (e.g., cricket scores) are refused before invoking Groq.
- **Verified citations & visible invalid-citation UI:** Every claim must cite a numbered passage `[n]`. A post-generation check validates cited numbers **and** flags `citations_valid = false` if an answer discusses a provision described as struck down/invalid in a retrieved source without explicitly calling it `invalid`, `struck down`, or `unconstitutional`. The UI renders an alert banner, status pill, and disabled red `[n!]` markers instead of pretending unverified output is trusted.
- **Judicial invalidation awareness:** Articles whose bare-act PDF omits strike-down footnotes (such as Article 368) skip the bare-act shortcut and pair the article with the corresponding *Minerva Mills* passage so the answer states clearly what was struck down.
- **Latency & free-tier survival:** Server-Sent Events (`status` → `token` → `done`) stream tokens as Groq generates them, exact-article questions skip the LLM entirely, an in-memory 50-entry LRU cache serves repeats instantly, the embedding model warms at startup, `TOP_K=4` / `max_tokens=512` keep prompts inside Groq's `8,000` TPM budget, and single-worker guards enforce `5/min` per IP, `80/day` global Groq calls, and max `1` in-flight generation.

## Potential of the Application

LexIndia's grounded retrieval design can scale cleanly into a practical legal research companion without abandoning verifiability:

- **Broader Indian legal corpus:** Adding more Supreme Court and High Court constitutional benches, Central Acts (BNS/BNSS/BSA, DPDP Act, IT Act), Law Commission reports, and Constituent Assembly Debates through the same manifest-driven ingest pipeline.
- **Opinion-level metadata & amendment tracking:** Tagging authoring judge, majority vs. dissenting/concurring opinion, and subsequent overruling links at ingest so answers strictly distinguish binding holdings from separate views.
- **Multilingual access:** Supporting Indian constitutional questions and explanations across scheduled languages while keeping primary citations anchored to the official text.
- **Study & clinic workflows:** Side-by-side bare-act + judgment comparison views, bookmarkable citation trails, and exportable research notes for law students, legal aid clinics, and journalists.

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

Open `http://localhost:5173`. Set `FRONTEND_ORIGIN=http://localhost:5173` in `.env` when running Vite separately from FastAPI; in single-service Docker/Render deployments, leave both `FRONTEND_ORIGIN` and `VITE_API_BASE` blank for same-origin requests.

## Configuration

All defaults live in a single place: [`backend/config.py`](backend/config.py).

| Variable | Default | Notes |
| --- | --- | --- |
| `GROQ_API_KEY` | *(required)* | Fails loudly at server startup if missing; not required for `backend.ingest`. Never commit `.env`. |
| `GROQ_MODEL` | `qwen/qwen3.8-27b` | Primary model (defined once in `backend/config.py`). |
| `GROQ_FALLBACK_MODEL` | `openai/gpt-oss-120b` | Used only if primary returns `model_not_found`. |
| `TOP_K` | `4` | Number of context passages returned per query. |
| `GROQ_MAX_TOKENS` | `512` | Max generated tokens per streamed answer. |
| `ANSWER_CACHE_MAX` | `50` | In-memory LRU cache capacity for normalized questions. |
| `PREWARM_CACHE` | `true` | Pre-warms the 10 demo questions into the cache in a background thread after the port is up. |
| `MAX_DISTANCE` | `1.2` | Single relevance gate threshold in `backend/config.py`. |
| `MAX_CHUNKS_PER_SOURCE` | `2` | Caps how many chunks any single judgment or article contributes to top-k. |
| `MAX_QUESTION_CHARS` | `500` | Input validation limit for `POST /ask`. |
| `FRONTEND_ORIGIN` | *(empty)* | Comma-separated allowed CORS origins. Empty adds no CORS middleware, which is correct for the single-service deployment where the API also serves the built UI. |

### Why `MAX_DISTANCE = 1.2`?

Measured against the ChromaDB index with `all-MiniLM-L6-v2` L2 distances:
- Valid constitutional and doctrine queries scored `0.540` to `1.102` (e.g., *Right to privacy* = `0.540`, *Article 32* = `0.737`, *basic structure* = `1.043`, *Article 356* = `1.095`, *Article 226* = `1.102`).
- Off-topic queries scored above `1.2` (e.g., *Who won the 2011 Cricket World Cup?* = `1.385`).

Setting `MAX_DISTANCE = 1.2` lets legitimate legal queries pass while refusing off-topic questions before calling Groq.

## Corpus & Manifest

Every source document and its origin URL is listed in [`data/manifest.json`](data/manifest.json) (`3,230` chunks total):
- `data/constitution.pdf` - the bare-act PDF, ingested under two hard checks: a floor of 448 extracted Articles and ten canary Articles that must all parse (`14, 19, 21, 32, 226, 334, 338, 356, 368, 370`). Ingest fails loudly if either check misses. The index reports its own live chunk count at `GET /health` (`total_chunks`).
- `data/judgements/` — **`11` landmark Supreme Court judgments** (`2,750` chunks):
  - **Article 21:** *A.K. Gopalan v. State of Madras* (1950), *Maneka Gandhi v. Union of India* (1978), *Justice K. S. Puttaswamy v. Union of India* (2017)
  - **Article 19:** *Shreya Singhal v. Union of India* (2015), *Anuradha Bhasin v. Union of India* (2020)
  - **Basic Structure:** *Kesavananda Bharati v. State of Kerala* (1973), *Indira Nehru Gandhi v. Raj Narain* (1975), *Minerva Mills Ltd. v. Union of India* (1980)
  - **Article 356:** *S.R. Bommai v. Union of India* (1994)
  - **Reservation (Article 16):** *Indra Sawhney v. Union of India* (1992)
  - **Equality & Privacy (Articles 14, 15, 19, 21):** *Navtej Singh Johar v. Union of India* (2018)

## Tests

```bash
.venv/bin/pytest backend/test_ask.py -v
```

Covers article-number and doctrine retrieval, per-source capping, PDF-vs-index canary checks, `/health` `200`/`503`, off-topic & missing-article refusals, direct-article fast path, LRU cache eviction, SSE streaming, `<think>` stripping, rate/daily/in-flight limits, struck-down validation, and legal precision regressions (`43` tests).

For the Playwright invalid-citation UI test (saves screenshot to `test_results/invalid_citation_ui.png`):

```bash
.venv/bin/pip install playwright && .venv/bin/python -m playwright install chromium
.venv/bin/pytest backend/test_invalid_citation_ui.py -v
```

## Docker (Single-Service Deploy)

The multi-stage [`Dockerfile`](Dockerfile) builds the React UI with `node:20-slim`, copies `dist/` into `./frontend/dist`, builds the ChromaDB index at image build time, and runs a single `uvicorn` worker behind `--proxy-headers --forwarded-allow-ips='*'`.

```bash
docker build -t lexindia .
docker run --rm -p 8000:8000 --env-file .env lexindia
```

Health check: `GET /health` returns HTTP `200` when ready and HTTP `503` when degraded (missing `GROQ_API_KEY`, missing/empty ChromaDB index).

## License

MIT — see [`LICENSE`](LICENSE).
