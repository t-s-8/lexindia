#!/usr/bin/env python3
"""
backend/main.py

FastAPI app for LexIndia:
- CORS for FRONTEND_ORIGIN
- GET /health endpoint (returns HTTP 503 when degraded)
- POST /ask taking {question: str}
- Article-number detection with Chroma metadata pre-filtering
- Per-source document cap (MAX_CHUNKS_PER_SOURCE)
- 20 requests per minute in-memory per-IP rate limit
- Relevance gate on Chroma vector distances (MAX_DISTANCE)
- Groq LLM completion with SYSTEM_PROMPT and context blocks
- Citation verification ([n])
- Clean 502/429 JSON error handling for Groq API errors
"""

import json
import logging
import os
import re
import threading
import time
from collections import defaultdict
from contextlib import asynccontextmanager
from datetime import date, datetime, timedelta, timezone
from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple

import chromadb
import groq
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from groq import Groq
from pydantic import BaseModel

from backend.config import (
    BASE_DIR,
    CHROMA_DB_DIR,
    COLLECTION_NAME,
    FRONTEND_ORIGIN,
    GROQ_FALLBACK_MODEL,
    GROQ_MODEL,
    MANIFEST_PATH,
    MAX_CHUNKS_PER_SOURCE,
    MAX_DISTANCE,
    MAX_QUESTION_CHARS,
    TOP_K,
    get_groq_api_key,
    require_groq_api_key,
)
from backend.prompts import REFUSAL_MESSAGE, SYSTEM_PROMPT

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("lexindia")

# Chroma collection handle
chroma_client: Optional[chromadb.PersistentClient] = None
collection: Optional[chromadb.Collection] = None


def get_collection() -> chromadb.Collection:
    """Lazily load existing persistent ChromaDB collection (never creates an empty one)."""
    global chroma_client, collection
    if collection is None:
        if not CHROMA_DB_DIR.exists():
            raise RuntimeError(
                f"ChromaDB persistent store not found at {CHROMA_DB_DIR}. "
                "Please run 'python -m backend.ingest' first."
            )
        chroma_client = chromadb.PersistentClient(path=str(CHROMA_DB_DIR))
        collection = chroma_client.get_collection(name=COLLECTION_NAME)
    return collection


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Loud startup check for Groq API key and ChromaDB readiness."""
    try:
        require_groq_api_key()
    except RuntimeError:
        logger.critical(
            "FATAL: GROQ_API_KEY is missing. Set GROQ_API_KEY in .env before starting LexIndia."
        )
        raise

    logger.info(
        f"Starting LexIndia | model={GROQ_MODEL} | fallback={GROQ_FALLBACK_MODEL} "
        f"| top_k={TOP_K} | max_distance={MAX_DISTANCE} | max_chunks_per_source={MAX_CHUNKS_PER_SOURCE}"
    )

    try:
        coll = get_collection()
        count = coll.count()
        if count == 0:
            logger.critical(
                f"Collection '{COLLECTION_NAME}' is empty (0 chunks). "
                "Run 'python -m backend.ingest' to populate the index."
            )
        else:
            logger.info(f"ChromaDB ready: collection='{COLLECTION_NAME}', total_chunks={count}")
    except Exception as e:
        logger.critical(f"ChromaDB startup check failed: {e}")

    yield


# Initialize FastAPI app
app = FastAPI(
    title="LexIndia API",
    description="Legal QA API over Indian Constitution and Supreme Court Judgments",
    version="1.0.0",
    lifespan=lifespan,
)

# Configure CORS (empty FRONTEND_ORIGIN => same-origin; no hardcoded localhost)
cors_origins = [o.strip() for o in FRONTEND_ORIGIN.split(",") if o.strip()]
if cors_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )


# In-memory per-IP rate limiting: 5 requests per minute, with empty-key pruning
RATE_LIMIT_REQUESTS = 5
RATE_LIMIT_WINDOW_SECS = 60.0
ip_request_history: Dict[str, List[float]] = {}
_rate_limit_lock = threading.Lock()


def check_rate_limit(client_ip: str) -> None:
    """Enforces 5 requests per minute per IP and prunes expired/empty IP entries."""
    now = time.time()
    cutoff = now - RATE_LIMIT_WINDOW_SECS
    with _rate_limit_lock:
        for ip in list(ip_request_history.keys()):
            kept = [ts for ts in ip_request_history[ip] if ts > cutoff]
            if kept:
                ip_request_history[ip] = kept
            else:
                del ip_request_history[ip]

        history = ip_request_history.get(client_ip, [])
        if len(history) >= RATE_LIMIT_REQUESTS:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=f"Rate limit exceeded. Maximum {RATE_LIMIT_REQUESTS} requests per minute allowed.",
                headers={"Retry-After": "60"},
            )
        history.append(now)
        ip_request_history[client_ip] = history


# Global daily Groq quota counter & single in-flight concurrency guard (single worker)
DAILY_GROQ_LIMIT = 80
MAX_IN_FLIGHT_GROQ = 1
_groq_guard_lock = threading.Lock()
daily_groq_date: Optional[date] = None
daily_groq_count: int = 0
in_flight_groq_calls: int = 0


def _seconds_until_utc_midnight() -> int:
    """Returns seconds remaining until next UTC midnight (minimum 1)."""
    now = datetime.now(timezone.utc)
    tomorrow = (now + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    return max(1, int((tomorrow - now).total_seconds()))


def _acquire_groq_slot() -> None:
    """
    Guards Groq calls with:
    - max 1 in-flight call (429 with Retry-After above that)
    - global daily counter capped at 80 (429 with Retry-After until UTC midnight)
    Incremented immediately before calling Groq.
    """
    global daily_groq_date, daily_groq_count, in_flight_groq_calls
    today = datetime.now(timezone.utc).date()
    with _groq_guard_lock:
        if daily_groq_date != today:
            daily_groq_date = today
            daily_groq_count = 0

        if in_flight_groq_calls >= MAX_IN_FLIGHT_GROQ:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Another legal query is currently being answered. Please retry shortly.",
                headers={"Retry-After": "5"},
            )

        if daily_groq_count >= DAILY_GROQ_LIMIT:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=f"Daily query limit ({DAILY_GROQ_LIMIT}) reached. Please try again tomorrow.",
                headers={"Retry-After": str(_seconds_until_utc_midnight())},
            )

        daily_groq_count += 1
        in_flight_groq_calls += 1


def _release_groq_slot() -> None:
    global in_flight_groq_calls
    with _groq_guard_lock:
        in_flight_groq_calls = max(0, in_flight_groq_calls - 1)


# Default case titles fallback (supplemented by data/manifest.json)
DEFAULT_FULL_CASE_TITLES = {
    "k. s. puttaswamy": "Justice K. S. Puttaswamy (Retd.) v. Union of India",
    "k s puttaswamy": "Justice K. S. Puttaswamy (Retd.) v. Union of India",
    "maneka gandhi": "Maneka Gandhi v. Union of India",
    "navtej singh johar": "Navtej Singh Johar v. Union of India",
    "shreya singhal": "Shreya Singhal v. Union of India",
    "kesavananda bharati": "Kesavananda Bharati v. State of Kerala",
}


@lru_cache(maxsize=1)
def _load_manifest_sources() -> Tuple[Dict[str, Any], ...]:
    """Reads and caches source entries from data/manifest.json."""
    if not MANIFEST_PATH.exists():
        return ()
    try:
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        return tuple(manifest.get("sources", []))
    except Exception as e:
        logger.warning(f"Failed to read manifest from {MANIFEST_PATH}: {e}")
        return ()


@lru_cache(maxsize=1)
def load_case_titles() -> Dict[str, str]:
    """Loads cached display titles for judgments from data/manifest.json."""
    titles = dict(DEFAULT_FULL_CASE_TITLES)
    for entry in _load_manifest_sources():
        if entry.get("type") == "judgment" and entry.get("case_name"):
            name = entry["case_name"]
            key = re.sub(r"[_\-]+", " ", name).lower().strip()
            titles[key] = entry.get("display_title", name)
            if entry.get("short_name"):
                s_key = re.sub(r"[_\-]+", " ", entry["short_name"]).lower().strip()
                titles[s_key] = entry.get("display_title", name)
    return titles


def format_source_title(meta: Dict[str, Any]) -> str:
    """
    Builds clean titles for context blocks and metadata:
    - Constitution: 'Article 21 - Protection of life and personal liberty'
    - Judgment: 'Maneka Gandhi v. Union of India (1978), page 12'
    """
    doc_type = meta.get("type", "")
    if doc_type == "constitution":
        art_num = meta.get("article_number", "")
        art_title = meta.get("article_title", "")
        return f"Article {art_num} - {art_title}"

    case = meta.get("case_name", "Unknown Case")
    clean_key = re.sub(r"[_\-]+", " ", case).lower().strip()
    case_titles = load_case_titles()
    case_title = case_titles.get(clean_key, case)
    year = meta.get("year")
    page = meta.get("page")

    year_str = f" ({year})" if year and year != 0 else ""
    page_str = f", page {page}" if page is not None else ""
    return f"{case_title}{year_str}{page_str}"


ARTICLE_MENTION_RE = re.compile(
    r"\b(?:articles?|arts?\.?)\s+([0-9]{1,3}[A-Za-z]?(?:\s*(?:,|and|&|or)\s*[0-9]{1,3}[A-Za-z]?)*)",
    re.IGNORECASE,
)


def extract_article_numbers(question: str) -> List[str]:
    """
    Detects explicit Constitutional article references in a user question.
    E.g.:
      'What is Article 32?' -> ['32']
      'Compare Articles 14, 19 and 21' -> ['14', '19', '21']
      'Explain Art. 21A' -> ['21A']
      'What about Section 66A?' -> []
    """
    found: List[str] = []
    seen = set()
    for match in ARTICLE_MENTION_RE.finditer(question):
        group = match.group(1)
        for token in re.findall(r"\b(\d{1,3}[A-Za-z]?)\b", group):
            normalized = token.upper()
            if normalized not in seen:
                seen.add(normalized)
                found.append(normalized)
    return found


def get_source_key(meta: Dict[str, Any]) -> str:
    """
    Returns the grouping key used to cap how many chunks a single source
    can contribute to the final top-K results.
    - Judgments are grouped by case_name so one long case cannot crowd out others.
    - Constitution articles are grouped by article_number so distinct articles can coexist.
    """
    if meta.get("type") == "constitution":
        return f"constitution:{str(meta.get('article_number', '')).strip().upper()}"
    return f"judgment:{str(meta.get('case_name', 'unknown')).strip().lower()}"


def select_diverse_chunks(
    candidates: List[Tuple[str, str, Dict[str, Any], Optional[float]]],
    top_k: int = TOP_K,
    max_per_source: int = MAX_CHUNKS_PER_SOURCE,
) -> List[Tuple[str, str, Dict[str, Any], Optional[float]]]:
    """
    Deduplicates by doc_id and caps each source document to at most `max_per_source`
    chunks while preserving candidate priority order.
    """
    selected: List[Tuple[str, str, Dict[str, Any], Optional[float]]] = []
    seen_ids = set()
    source_counts: Dict[str, int] = defaultdict(int)

    for doc_id, doc_text, meta, distance in candidates:
        if doc_id in seen_ids:
            continue
        source_key = get_source_key(meta)
        if source_counts[source_key] >= max_per_source:
            continue
        seen_ids.add(doc_id)
        source_counts[source_key] += 1
        selected.append((doc_id, doc_text, meta, distance))
        if len(selected) >= top_k:
            break

    return selected


def _sort_article_chunk_key(item: Tuple[str, str, Dict[str, Any]]) -> Tuple[int, str]:
    """Sorts sub-chunks of an article in natural order (sub_1, sub_2, ...)."""
    doc_id = item[0]
    m = re.search(r"_sub_(\d+)$", doc_id)
    return (int(m.group(1)) if m else 0, doc_id)


@lru_cache(maxsize=1)
def _load_case_aliases() -> Tuple[Tuple[str, Tuple[str, ...]], ...]:
    """Builds cached (case_name, aliases) tuples from data/manifest.json."""
    generic_last_words = {"gandhi", "singh", "state", "india", "mills", "ltd", "ors"}
    entries: List[Tuple[str, Tuple[str, ...]]] = []
    for entry in _load_manifest_sources():
        if entry.get("type") == "judgment" and entry.get("case_name"):
            cname = entry["case_name"]
            aliases = [cname]
            if entry.get("short_name"):
                aliases.append(entry["short_name"])
            cleaned = re.sub(r"[^a-z0-9]+", " ", cname.lower()).strip()
            parts = cleaned.split()
            if len(parts) >= 2 and parts[-1] not in generic_last_words:
                aliases.append(parts[-1])
            if "indira" in cleaned and "gandhi" in cleaned:
                aliases.extend(["indira nehru gandhi", "raj narain"])
            if "maneka" in cleaned:
                aliases.append("maneka gandhi")
            if "navtej" in cleaned:
                aliases.extend(["navtej singh johar", "navtej"])
            if "shreya" in cleaned:
                aliases.append("shreya singhal")
            if "kesavananda" in cleaned:
                aliases.append("kesavananda")
            if "gopalan" in cleaned:
                aliases.append("gopalan")
            if "minerva" in cleaned:
                aliases.append("minerva mills")
            if "sawhney" in cleaned:
                aliases.append("indra sawhney")
            if "bommai" in cleaned:
                aliases.append("bommai")
            if "anuradha" in cleaned:
                aliases.append("anuradha bhasin")
            entries.append((cname, tuple(aliases)))
    return tuple(entries)


def match_case_names(question: str) -> List[str]:
    """
    Detects explicit references to landmark cases in the corpus using cached manifest metadata.
    Returns canonical Chroma `case_name` values so named-case queries always pull
    relevant passages from that judgment (still capped by MAX_CHUNKS_PER_SOURCE).
    """
    q_norm = re.sub(r"[^a-z0-9]+", " ", question.lower()).strip()
    if not q_norm:
        return []

    matched: List[str] = []
    seen = set()
    for cname, aliases in _load_case_aliases():
        if cname in seen:
            continue
        for alias in aliases:
            a_norm = re.sub(r"[^a-z0-9]+", " ", alias.lower()).strip()
            if a_norm and re.search(rf"\b{re.escape(a_norm)}\b", q_norm):
                seen.add(cname)
                matched.append(cname)
                break

    return matched


def retrieve_sources(
    coll: chromadb.Collection,
    question: str,
    top_k: int = TOP_K,
    max_per_source: int = MAX_CHUNKS_PER_SOURCE,
) -> Tuple[List[Tuple[str, str, Dict[str, Any], Optional[float]]], Optional[float], bool]:
    """
    Retrieves up to `top_k` diverse chunks for `question`.

    Returns:
        (selected_chunks, best_distance, missing_requested_article)
    """
    article_nums = extract_article_numbers(question)
    matched_cases = match_case_names(question)
    exact_candidates: List[Tuple[str, str, Dict[str, Any], Optional[float]]] = []
    matched_article_count = 0

    if article_nums:
        for art_num in article_nums:
            art_res = coll.get(
                where={"$and": [{"type": "constitution"}, {"article_number": art_num}]},
                include=["documents", "metadatas"],
            )
            art_ids = art_res.get("ids") or []
            art_docs = art_res.get("documents") or []
            art_metas = art_res.get("metadatas") or []

            if not art_ids:
                continue

            matched_article_count += 1
            paired = sorted(
                zip(art_ids, art_docs, art_metas),
                key=_sort_article_chunk_key,
            )

            # Rank sub-chunks of the matched article semantically via Chroma distances
            try:
                dist_res = coll.query(
                    query_texts=[question],
                    n_results=min(len(art_ids), max_per_source),
                    where={"$and": [{"type": "constitution"}, {"article_number": art_num}]},
                    include=["documents", "metadatas", "distances"],
                )
                r_ids = dist_res.get("ids", [[]])[0]
                r_docs = dist_res.get("documents", [[]])[0]
                r_metas = dist_res.get("metadatas", [[]])[0]
                r_dists = dist_res.get("distances", [[]])[0]
                for doc_id, doc_text, meta, dist in zip(r_ids, r_docs, r_metas, r_dists):
                    meta_dict = meta if isinstance(meta, dict) else {}
                    exact_candidates.append((str(doc_id), doc_text, meta_dict, dist))
            except Exception as e:
                logger.warning(
                    f"Semantic ranking failed for Article {art_num}; falling back to chunk order: {e}"
                )
                for doc_id, doc_text, meta in paired[:max_per_source]:
                    meta_dict = meta if isinstance(meta, dict) else {}
                    exact_candidates.append((str(doc_id), doc_text, meta_dict, None))

        # Refuse honestly only when article(s) were explicitly requested, NONE exist
        # in the Constitution index (e.g., Article 500), AND no named judgment matches
        # (so questions like "Indira Nehru Gandhi on repealed Article 329A" still work).
        if matched_article_count == 0 and not matched_cases:
            logger.info(
                f"Requested article(s) {article_nums} not found in index; refusing query."
            )
            return [], None, True

    # Pull top semantically relevant passages from any explicitly named case(s)
    case_candidates: List[Tuple[str, str, Dict[str, Any], Optional[float]]] = []
    for cname in matched_cases:
        try:
            case_res = coll.query(
                query_texts=[question],
                n_results=max_per_source,
                where={"$and": [{"type": "judgment"}, {"case_name": cname}]},
                include=["documents", "metadatas", "distances"],
            )
            c_ids = case_res.get("ids", [[]])[0]
            c_docs = case_res.get("documents", [[]])[0]
            c_metas = case_res.get("metadatas", [[]])[0]
            c_dists = case_res.get("distances", [[]])[0]
            for doc_id, doc_text, meta, dist in zip(c_ids, c_docs, c_metas, c_dists):
                case_candidates.append(
                    (str(doc_id), doc_text, meta if isinstance(meta, dict) else {}, dist)
                )
        except Exception as e:
            logger.warning(f"Case-filtered query failed for '{cname}': {e}")

    # Over-fetch vector results dynamically (clamped to collection size)
    total_chunks = coll.count()
    if total_chunks == 0:
        return [], None, False
    fetch_k = min(max(top_k * 20, 120), total_chunks)
    results = coll.query(
        query_texts=[question],
        n_results=fetch_k,
        include=["documents", "metadatas", "distances"],
    )

    doc_ids = results.get("ids", [[]])[0]
    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    vector_candidates: List[Tuple[str, str, Dict[str, Any], Optional[float]]] = [
        (str(doc_id), doc_text, meta if isinstance(meta, dict) else {}, dist)
        for doc_id, doc_text, meta, dist in zip(doc_ids, documents, metadatas, distances)
    ]

    # Priority order: exact article matches -> named-case matches -> vector search
    combined = exact_candidates + case_candidates + vector_candidates
    selected = select_diverse_chunks(combined, top_k=top_k, max_per_source=max_per_source)

    # Compute best_distance from exact/case matches and vector matches
    priority_dists = [
        c[3] for c in (exact_candidates + case_candidates) if c[3] is not None
    ]
    vec_best = distances[0] if distances else None
    if priority_dists and vec_best is not None:
        best_distance = min(vec_best, min(priority_dists))
    elif priority_dists:
        best_distance = min(priority_dists)
    else:
        best_distance = vec_best

    return selected, best_distance, False


def strip_thinking_tags(text: str) -> str:
    """Removes <think>...</think> reasoning blocks (including unclosed truncated ones)."""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    cleaned = re.sub(r"<think>.*$", "", cleaned, flags=re.DOTALL | re.IGNORECASE)
    return cleaned.strip()


class AskRequest(BaseModel):
    question: str


class SourceItem(BaseModel):
    id: str
    title: str
    text: str
    metadata: Dict[str, Any]
    citation_number: Optional[int] = None


class AskResponse(BaseModel):
    answer: str
    sources: List[SourceItem]
    refused: bool
    citations_valid: bool
    best_distance: Optional[float] = None


@app.get("/health")
def health_check():
    """
    Health check endpoint.
    Returns HTTP 200 when healthy, HTTP 503 when degraded (missing key, missing/empty index, error).
    """
    active_key = get_groq_api_key()
    if not active_key:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"status": "degraded", "error": "GROQ_API_KEY is missing."},
        )

    try:
        coll = get_collection()
        count = coll.count()
        if count == 0:
            return JSONResponse(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                content={
                    "status": "degraded",
                    "collection": COLLECTION_NAME,
                    "total_chunks": 0,
                    "error": "ChromaDB collection is empty. Run python -m backend.ingest.",
                },
            )
        return {
            "status": "ok",
            "collection": COLLECTION_NAME,
            "total_chunks": count,
            "model": GROQ_MODEL,
        }
    except Exception as e:
        logger.error(f"Health check error: {e}")
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"status": "degraded", "error": str(e)},
        )


@app.post("/ask", response_model=AskResponse)
async def ask_question(payload: AskRequest, request: Request):
    """
    POST /ask:
    a) Validate: strip question, reject empty or longer than MAX_QUESTION_CHARS with 400.
    b) Retrieve top TOP_K chunks with article-number pre-filtering and per-source cap.
    c) RELEVANCE GATE: if no results, missing requested article, or best distance > MAX_DISTANCE,
       return refusal without calling LLM.
    d) Build numbered context blocks.
    e) Call Groq SDK with SYSTEM_PROMPT.
    f) CITATION CHECK: verify [n] numbers from answer; check validity.
    g) Return {answer, sources, refused, citations_valid, best_distance}.
    """
    # Rate limit check per IP
    client_ip = request.client.host if request.client else "127.0.0.1"
    check_rate_limit(client_ip)

    # a) Validate question
    raw_question = payload.question
    if raw_question is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Question is required.",
        )

    question = raw_question.strip()
    if not question:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Question cannot be empty or whitespace only.",
        )

    if len(question) > MAX_QUESTION_CHARS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Question exceeds maximum length of {MAX_QUESTION_CHARS} characters.",
        )

    # b) Retrieve diverse chunks with article-number pre-filtering
    try:
        coll = get_collection()
        selected_chunks, best_distance, missing_article = retrieve_sources(
            coll,
            question,
            top_k=TOP_K,
            max_per_source=MAX_CHUNKS_PER_SOURCE,
        )
    except Exception as e:
        logger.error(f"ChromaDB query error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Vector search failed: {str(e)}",
        )

    logger.info(
        f"Query: '{question}' | Best distance: {best_distance} "
        f"(Threshold: {MAX_DISTANCE}) | Selected: {len(selected_chunks)}"
    )

    # c) RELEVANCE GATE
    if (
        missing_article
        or not selected_chunks
        or best_distance is None
        or best_distance > MAX_DISTANCE
    ):
        logger.info(
            f"Relevance gate triggered: question='{question}', "
            f"best_distance={best_distance}, missing_article={missing_article}"
        )
        return AskResponse(
            answer=REFUSAL_MESSAGE,
            sources=[],
            refused=True,
            citations_valid=True,
            best_distance=best_distance,
        )

    # d) Build numbered context blocks
    all_candidate_sources: List[SourceItem] = []
    context_blocks_list: List[str] = []

    for idx, (doc_id, doc_text, meta_dict, _dist) in enumerate(selected_chunks, start=1):
        title = format_source_title(meta_dict)

        context_blocks_list.append(f"[{idx}] {title}\n{doc_text}")

        all_candidate_sources.append(
            SourceItem(
                id=str(doc_id),
                title=title,
                text=doc_text,
                metadata=meta_dict,
                citation_number=idx,
            )
        )

    context_blocks = "\n\n".join(context_blocks_list)

    # e) Call Groq with official SDK (daily counter + in-flight cap enforced right before call)
    _acquire_groq_slot()
    try:
        active_key = require_groq_api_key()
        client = Groq(api_key=active_key)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Context passages:\n{context_blocks}\n\nQuestion: {question}",
            },
        ]
        try:
            response = client.chat.completions.create(
                model=GROQ_MODEL,
                temperature=0,
                max_tokens=1000,
                messages=messages,
            )
            raw_answer = response.choices[0].message.content or ""
        except groq.APIError as e:
            if (
                "model_not_found" in str(e).lower()
                and GROQ_FALLBACK_MODEL
                and GROQ_MODEL != GROQ_FALLBACK_MODEL
            ):
                logger.warning(
                    f"Configured model '{GROQ_MODEL}' not found for this key. "
                    f"Falling back to '{GROQ_FALLBACK_MODEL}'..."
                )
                response = client.chat.completions.create(
                    model=GROQ_FALLBACK_MODEL,
                    temperature=0,
                    max_tokens=1000,
                    messages=messages,
                )
                raw_answer = response.choices[0].message.content or ""
            else:
                raise
        answer = strip_thinking_tags(raw_answer)
    except HTTPException:
        raise
    except groq.RateLimitError as e:
        logger.error(f"Groq RateLimitError: {e}")
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Groq API rate limit exceeded. Please try again later.",
        )
    except groq.AuthenticationError as e:
        logger.error(f"Groq AuthenticationError: {e}")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Groq API authentication failed. Please verify your GROQ_API_KEY in .env.",
        )
    except groq.APITimeoutError as e:
        logger.error(f"Groq APITimeoutError: {e}")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Groq API request timed out. Please retry.",
        )
    except groq.APIConnectionError as e:
        logger.error(f"Groq APIConnectionError: {e}")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Failed to connect to Groq API. Please check network connectivity.",
        )
    except groq.APIError as e:
        logger.error(f"Groq APIError: {e}")
        error_msg = getattr(e, "message", str(e))
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Groq API error: {error_msg}",
        )
    except Exception as e:
        logger.error(f"Unexpected error calling Groq: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected internal error occurred during text generation.",
        )
    finally:
        _release_groq_slot()

    # f) CITATION CHECK
    cited_nums = [int(n) for n in re.findall(r"\[(\d+)\]", answer)]
    valid_source_indices = set(range(1, len(all_candidate_sources) + 1))

    is_refusal = (
        answer == REFUSAL_MESSAGE
        or REFUSAL_MESSAGE.lower() in answer.lower()
        or "don't have enough information in my sources" in answer.lower()
    )

    citations_valid = True

    invalid_citations = [n for n in cited_nums if n not in valid_source_indices]
    if invalid_citations:
        citations_valid = False
        logger.warning(
            f"Answer cited invalid source numbers: {invalid_citations}. "
            f"Valid range is 1..{len(all_candidate_sources)}"
        )

    if not cited_nums and not is_refusal:
        citations_valid = False
        logger.warning("Answer has no citations and is not the refusal message.")

    # g) Return sources: empty if refused, otherwise all retrieved context sources
    refused = is_refusal
    returned_sources = [] if is_refusal else all_candidate_sources

    return AskResponse(
        answer=answer,
        sources=returned_sources,
        refused=refused,
        citations_valid=citations_valid,
        best_distance=best_distance,
    )


# Mount built React UI at "/" after API routes (/health, /ask) are registered
FRONTEND_DIST_DIR = BASE_DIR / "frontend" / "dist"
if FRONTEND_DIST_DIR.is_dir():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIST_DIR), html=True), name="ui")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("backend.main:app", host="127.0.0.1", port=8000, reload=True)
