#!/usr/bin/env python3
"""
backend/main.py

FastAPI app for LexIndia:
- CORS for FRONTEND_ORIGIN
- GET /health endpoint (returns HTTP 503 when degraded)
- POST /ask taking {question: str}
- Article-number detection with Chroma metadata pre-filtering
- Per-source document cap (MAX_CHUNKS_PER_SOURCE)
- 5 requests per minute in-memory per-IP rate limit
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
from collections import OrderedDict, defaultdict
from contextlib import asynccontextmanager
from datetime import date, datetime, timedelta, timezone
from functools import lru_cache
from typing import Any, Dict, Generator, Iterator, List, Optional, Tuple

import chromadb
import groq
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from groq import Groq
from pydantic import BaseModel

from backend.config import (
    ANSWER_CACHE_MAX,
    BASE_DIR,
    CHROMA_DB_DIR,
    COLLECTION_NAME,
    DEMO_QUESTIONS,
    FRONTEND_ORIGIN,
    GROQ_FALLBACK_MODEL,
    GROQ_MAX_TOKENS,
    GROQ_MODEL,
    MANIFEST_PATH,
    MAX_CHUNKS_PER_SOURCE,
    MAX_DISTANCE,
    MAX_QUESTION_CHARS,
    PREWARM_CACHE,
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


def _warm_embedding_model(coll: chromadb.Collection) -> None:
    """Eagerly loads ChromaDB's local ONNX MiniLM model into RAM during startup."""
    t0 = time.perf_counter()
    coll.query(query_texts=["constitution"], n_results=1, include=[])
    logger.info(f"Embedding model warmed up in {time.perf_counter() - t0:.2f}s")


def _prewarm_demo_cache(coll: chromadb.Collection) -> None:
    """Pre-computes likely demo questions into the in-memory LRU cache at startup."""
    warmed = 0
    for q in DEMO_QUESTIONS:
        if _cache_get(q) is not None:
            continue
        try:
            selected_chunks, best_distance, missing_article = retrieve_sources(
                coll,
                q,
                top_k=TOP_K,
                max_per_source=MAX_CHUNKS_PER_SOURCE,
            )
            if (
                missing_article
                or not selected_chunks
                or (best_distance is not None and best_distance > MAX_DISTANCE)
            ):
                _cache_put(
                    q,
                    {
                        "answer": REFUSAL_MESSAGE,
                        "sources": [],
                        "refused": True,
                        "citations_valid": True,
                        "best_distance": best_distance,
                        "direct_article": False,
                    },
                )
                warmed += 1
                continue

            direct = build_direct_article_result(q, selected_chunks, best_distance)
            if direct is not None:
                _cache_put(q, direct)
                warmed += 1
                continue

            # Doctrine demo questions call Groq once during boot (respecting daily counter)
            sources = _build_source_items(selected_chunks)
            context_blocks = _build_context_blocks(sources)
            _acquire_groq_slot()
            try:
                answer = "".join(stream_groq_answer(context_blocks, q)).strip()
            finally:
                _release_groq_slot()

            refused, citations_valid = evaluate_citations(answer, sources)
            if citations_valid:
                _cache_put(
                    q,
                    {
                        "answer": answer,
                        "sources": [] if refused else [s.model_dump() for s in sources],
                        "refused": refused,
                        "citations_valid": citations_valid,
                        "best_distance": best_distance,
                        "direct_article": False,
                    },
                )
                warmed += 1
        except Exception as e:
            logger.warning(f"Startup cache pre-warm skipped for '{q}': {e}")
    logger.info(f"Pre-warmed {warmed}/{len(DEMO_QUESTIONS)} demo questions into LRU cache")


# Set once the background warm-up finishes; useful for logs and future readiness checks.
_warmup_done = threading.Event()


def _run_warmup(coll: chromadb.Collection) -> None:
    """Embedding-model load + demo cache pre-warm, run off the startup path."""
    t0 = time.perf_counter()
    try:
        _warm_embedding_model(coll)
        if PREWARM_CACHE:
            _prewarm_demo_cache(coll)
    except Exception as e:
        logger.warning(f"Background warm-up failed: {e}")
    finally:
        _warmup_done.set()
        logger.info(f"Warm-up finished in {time.perf_counter() - t0:.2f}s")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Loud startup check, then warm-up in a daemon thread so the port binds first."""
    try:
        require_groq_api_key()
    except RuntimeError:
        logger.critical(
            "FATAL: GROQ_API_KEY is missing. Set GROQ_API_KEY in .env before starting LexIndia."
        )
        raise

    logger.info(
        f"Starting LexIndia | model={GROQ_MODEL} | fallback={GROQ_FALLBACK_MODEL} "
        f"| top_k={TOP_K} | max_tokens={GROQ_MAX_TOKENS} | max_distance={MAX_DISTANCE} "
        f"| max_chunks_per_source={MAX_CHUNKS_PER_SOURCE} | cache_max={ANSWER_CACHE_MAX}"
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
            # Warm-up no longer blocks startup: uvicorn binds the port as soon as this
            # lifespan yields. Live requests reuse the same collection handle and, until
            # warm-up finishes, simply pay the cold embedding cost on their own query.
            threading.Thread(
                target=_run_warmup,
                args=(coll,),
                name="lexindia-warmup",
                daemon=True,
            ).start()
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


# In-memory LRU cache for normalized questions (last ANSWER_CACHE_MAX answers)
answer_cache: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
_cache_lock = threading.Lock()


def normalize_question(question: str) -> str:
    """Normalizes question text for cache lookup."""
    return re.sub(r"\s+", " ", question.strip().lower()).rstrip("?.! ")


def _cache_get(question: str) -> Optional[Dict[str, Any]]:
    key = normalize_question(question)
    with _cache_lock:
        entry = answer_cache.get(key)
        if entry is None:
            return None
        answer_cache.move_to_end(key)
        return entry


def _cache_put(question: str, payload: Dict[str, Any]) -> None:
    key = normalize_question(question)
    with _cache_lock:
        answer_cache[key] = payload
        answer_cache.move_to_end(key)
        while len(answer_cache) > ANSWER_CACHE_MAX:
            answer_cache.popitem(last=False)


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


# Articles whose bare-act PDF prints clauses later struck down by the Supreme Court
# without the editorial footnote; skip the direct-article shortcut and include the
# corresponding strike-down judgment passage so the LLM states the current law accurately.
JUDICIALLY_INVALIDATED_ARTICLES: Dict[str, Tuple[str, str]] = {
    "368": ("Minerva Mills", "Clause 4 of Article 368 clause 5 struck down unconstitutional"),
}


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

            if len(art_ids) <= max_per_source:
                # The whole Article fits in the answer, so there is nothing to rank.
                # Skipping the query also skips a full query embedding, which is the
                # single most expensive step of a request on a slow CPU.
                for doc_id, doc_text, meta in paired:
                    exact_candidates.append(
                        (str(doc_id), doc_text, meta if isinstance(meta, dict) else {}, None)
                    )
                continue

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
    # Also attach the strike-down judgment passage for articles whose bare-act PDF omits the footnote
    invalidated_specs = [
        JUDICIALLY_INVALIDATED_ARTICLES[a]
        for a in article_nums
        if a in JUDICIALLY_INVALIDATED_ARTICLES
    ]
    for cname, inv_query in invalidated_specs:
        try:
            inv_res = coll.query(
                query_texts=[inv_query],
                n_results=1,
                where={"$and": [{"type": "judgment"}, {"case_name": cname}]},
                include=["documents", "metadatas", "distances"],
            )
            for doc_id, doc_text, meta, dist in zip(
                inv_res.get("ids", [[]])[0],
                inv_res.get("documents", [[]])[0],
                inv_res.get("metadatas", [[]])[0],
                inv_res.get("distances", [[]])[0],
            ):
                case_candidates.append(
                    (str(doc_id), doc_text, meta if isinstance(meta, dict) else {}, dist)
                )
        except Exception as e:
            logger.warning(f"Invalidation context query failed for '{cname}': {e}")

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

    # The question named Article(s) we already have, named no case, and none of them
    # needs a strike-down passage: the direct path answers from these exact chunks, and
    # any other Article a corpus-wide search added would be filtered out anyway. Return
    # now and skip that search, which costs a second query embedding for nothing.
    if matched_article_count and not matched_cases and not invalidated_specs:
        priority_dists = [c[3] for c in exact_candidates if c[3] is not None]
        return (
            select_diverse_chunks(exact_candidates, top_k=top_k, max_per_source=max_per_source),
            min(priority_dists) if priority_dists else None,
            False,
        )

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
    cached: bool = False
    direct_article: bool = False


def _build_source_items(
    selected_chunks: List[Tuple[str, str, Dict[str, Any], Optional[float]]],
) -> List[SourceItem]:
    items: List[SourceItem] = []
    for idx, (doc_id, doc_text, meta_dict, _dist) in enumerate(selected_chunks, start=1):
        items.append(
            SourceItem(
                id=str(doc_id),
                title=format_source_title(meta_dict),
                text=doc_text,
                metadata=meta_dict,
                citation_number=idx,
            )
        )
    return items


def _build_context_blocks(sources: List[SourceItem]) -> str:
    return "\n\n".join(
        f"[{s.citation_number}] {s.title}\n{s.text}" for s in sources
    )


# A chunk can run past the end of its own Article: ingest keeps any heading it did not
# recognise inside the previous Article's body (e.g. the omitted Article 132A stub ends
# up inside Article 32, and Part/Chapter headings ride along too). Matches the next
# Article, Part or Chapter heading.
_NEXT_HEADING_RE = re.compile(
    r"(?:^|\n)\s*(?:PART\s+[IVXLC]+\b|CHAPTER\s+[IVXLC]+\b|(?:\d+\[|\*+\[|\[)?(\d+[A-Z]?)\.\s*(?:\d+\[|\*+\[|\[)?[A-Z])",
    re.MULTILINE,
)


def _trim_to_article_boundary(text: str, article_number: str) -> str:
    """Cuts chunk text at the next Article/Part/Chapter heading so it ends with the asked Article."""
    own = str(article_number).upper()
    for m in _NEXT_HEADING_RE.finditer(text):
        if m.start() == 0:
            continue  # the chunk's own heading
        num = (m.group(1) or "").upper()
        if num and num == own:
            continue  # the same Article's heading repeated inside its own body
        return text[: m.start()].rstrip()
    return text.rstrip()


def build_direct_article_result(
    question: str,
    selected_chunks: List[Tuple[str, str, Dict[str, Any], Optional[float]]],
    best_distance: Optional[float],
) -> Optional[Dict[str, Any]]:
    """
    Skips LLM generation when the user asks directly about specific Constitution
    article(s) (without naming a court case) and the article is found under MAX_DISTANCE.
    """
    article_nums = extract_article_numbers(question)
    if not article_nums or match_case_names(question):
        return None
    if any(a.upper() in JUDICIALLY_INVALIDATED_ARTICLES for a in article_nums):
        return None
    # A named Article that exists in the index is answered from that Article: no vector
    # distance is needed to decide it is on topic, so None means "exact Article match".
    if best_distance is not None and best_distance > MAX_DISTANCE:
        return None

    requested = {a.upper() for a in article_nums}
    direct_chunks = [
        item
        for item in selected_chunks
        if item[2].get("type") == "constitution"
        and str(item[2].get("article_number", "")).upper() in requested
    ]
    if not direct_chunks:
        return None

    sources = _build_source_items(
        [
            (
                doc_id,
                _trim_to_article_boundary(doc_text, meta_dict.get("article_number", "")),
                meta_dict,
                dist,
            )
            for doc_id, doc_text, meta_dict, dist in direct_chunks
        ]
    )
    sections = [
        f"**{s.title}** [{s.citation_number}]\n\n{s.text.strip()}" for s in sources
    ]
    answer = "\n\n---\n\n".join(sections)
    return {
        "answer": answer,
        "sources": [s.model_dump() for s in sources],
        "refused": False,
        "citations_valid": True,
        "best_distance": best_distance,
        "direct_article": True,
    }


_PROVISION_RE = re.compile(
    r"\b(?:(article|art\.?)\s+(\d+[A-Za-z]?)|(section|sec\.?)\s+(\d+[A-Za-z]?)|clauses?\s*\(?\s*(\d+)\s*\)?)",
    re.IGNORECASE,
)
_STRUCK_DOWN_SOURCE_RE = re.compile(
    r"\b(?:struck\s+down|striking\s+down|unconstitutional|invalid(?:ated)?|ultra\s+vires|void|beyond\s+(?:the\s+)?amending\s+power)\b",
    re.IGNORECASE,
)
_STRUCK_DOWN_ACK_RE = re.compile(
    r"\b(?:invalid|struck\s+down|unconstitutional)\b",
    re.IGNORECASE,
)


def _extract_provisions(text: str) -> set[str]:
    provs: set[str] = set()
    for m in _PROVISION_RE.finditer(text):
        if m.group(1) and m.group(2):
            provs.add(f"article {m.group(2).lower()}")
        elif m.group(3) and m.group(4):
            provs.add(f"section {m.group(4).lower()}")
        elif m.group(5):
            provs.add(f"clause {m.group(5).lower()}")
    return provs


def has_unflagged_struck_down_provision(answer: str, sources: List[SourceItem]) -> bool:
    """
    Returns True when a retrieved passage describes a provision as struck down/invalid
    and the answer discusses that same provision without stating 'invalid', 'struck down',
    or 'unconstitutional'.
    """
    if _STRUCK_DOWN_ACK_RE.search(answer):
        return False

    answer_provs = _extract_provisions(answer)
    if not answer_provs:
        return False

    for src in sources:
        src_text = src.text or ""
        # Inspect sentences where a strike-down phrase occurs so unrelated articles
        # mentioned elsewhere in the same chunk do not false-positive.
        for sent in re.split(r"(?<=[.!?])\s+", src_text):
            if not _STRUCK_DOWN_SOURCE_RE.search(sent):
                continue
            struck_provs = _extract_provisions(sent)
            if answer_provs & struck_provs:
                return True
    return False


def evaluate_citations(answer: str, sources: List[SourceItem]) -> Tuple[bool, bool]:
    """Returns (is_refusal, citations_valid) for a generated answer."""
    num_sources = len(sources)
    cited_nums = [int(n) for n in re.findall(r"\[(\d+)\]", answer)]
    valid_source_indices = set(range(1, num_sources + 1))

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
            f"Valid range is 1..{num_sources}"
        )

    if not cited_nums and not is_refusal:
        citations_valid = False
        logger.warning("Answer has no citations and is not the refusal message.")

    if not is_refusal and has_unflagged_struck_down_provision(answer, sources):
        citations_valid = False
        logger.warning(
            "Answer discusses a provision described as struck down/invalid in retrieved "
            "sources without flagging it as invalid, struck down, or unconstitutional."
        )

    return is_refusal, citations_valid


def _create_groq_stream(client: Groq, messages: List[Dict[str, str]]):
    """Opens a Groq streaming completion, falling back if the primary model is missing."""
    try:
        return client.chat.completions.create(
            model=GROQ_MODEL,
            temperature=0,
            max_tokens=GROQ_MAX_TOKENS,
            stream=True,
            messages=messages,
        )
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
            return client.chat.completions.create(
                model=GROQ_FALLBACK_MODEL,
                temperature=0,
                max_tokens=GROQ_MAX_TOKENS,
                stream=True,
                messages=messages,
            )
        raise


def stream_groq_answer(context_blocks: str, question: str) -> Generator[str, None, None]:
    """
    Yields visible text tokens from Groq streaming completion while stripping
    any <think>...</think> reasoning blocks on the fly.
    """
    active_key = require_groq_api_key()
    client = Groq(api_key=active_key)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"Context passages:\n{context_blocks}\n\nQuestion: {question}",
        },
    ]
    stream = _create_groq_stream(client, messages)

    in_think = False
    buf = ""
    open_tag = "<think>"
    close_tag = "</think>"

    for chunk in stream:
        if not chunk.choices:
            continue
        delta = chunk.choices[0].delta.content or ""
        if not delta:
            continue
        buf += delta

        while buf:
            if in_think:
                end_idx = buf.lower().find(close_tag)
                if end_idx == -1:
                    # Keep only enough tail to catch split closing tag
                    if len(buf) > len(close_tag):
                        buf = buf[-(len(close_tag) - 1):]
                    break
                buf = buf[end_idx + len(close_tag):]
                in_think = False
            else:
                start_idx = buf.lower().find(open_tag)
                if start_idx != -1:
                    if start_idx > 0:
                        yield buf[:start_idx]
                    buf = buf[start_idx + len(open_tag):]
                    in_think = True
                    continue
                # Hold back possible partial "<think>" prefix at end of chunk
                hold = 0
                low_buf = buf.lower()
                for k in range(1, min(len(open_tag), len(buf) + 1)):
                    if low_buf.endswith(open_tag[:k]):
                        hold = k
                if hold:
                    emit = buf[:-hold]
                    buf = buf[-hold:]
                    if emit:
                        yield emit
                    break
                yield buf
                buf = ""

    if not in_think and buf:
        yield buf


def _sse_event(event: str, data: Dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def _map_groq_exception(e: Exception) -> Tuple[int, str]:
    if isinstance(e, groq.RateLimitError):
        logger.error(f"Groq RateLimitError: {e}")
        return status.HTTP_429_TOO_MANY_REQUESTS, "Groq API rate limit exceeded. Please try again later."
    if isinstance(e, groq.AuthenticationError):
        logger.error(f"Groq AuthenticationError: {e}")
        return status.HTTP_502_BAD_GATEWAY, "Groq API authentication failed. Please verify your GROQ_API_KEY in .env."
    if isinstance(e, groq.APITimeoutError):
        logger.error(f"Groq APITimeoutError: {e}")
        return status.HTTP_502_BAD_GATEWAY, "Groq API request timed out. Please retry."
    if isinstance(e, groq.APIConnectionError):
        logger.error(f"Groq APIConnectionError: {e}")
        return status.HTTP_502_BAD_GATEWAY, "Failed to connect to Groq API. Please check network connectivity."
    if isinstance(e, groq.APIError):
        logger.error(f"Groq APIError: {e}")
        return status.HTTP_502_BAD_GATEWAY, f"Groq API error: {getattr(e, 'message', str(e))}"
    logger.error(f"Unexpected error calling Groq: {e}")
    return status.HTTP_500_INTERNAL_SERVER_ERROR, "An unexpected internal error occurred during text generation."


def _sse_response_headers() -> Dict[str, str]:
    return {
        "Cache-Control": "no-cache",
        "Connection": "keep-alive",
        "X-Accel-Buffering": "no",
    }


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


@app.post("/ask")
async def ask_question(payload: AskRequest, request: Request):
    """
    POST /ask:
    - Returns Server-Sent Events (status / token / done / error) when client sends
      `Accept: text/event-stream`, or JSON AskResponse otherwise.
    - Serves cached answers from the 50-entry LRU cache immediately (0 Groq calls).
    - Serves confident exact-article questions directly from ChromaDB (0 Groq calls).
    - Streams Groq completion with TOP_K=4 and GROQ_MAX_TOKENS=512 for doctrine questions.
    """
    client_ip = request.client.host if request.client else "127.0.0.1"
    check_rate_limit(client_ip)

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

    wants_sse = "text/event-stream" in request.headers.get("accept", "").lower()

    # 1. Check in-memory LRU cache first (0 embedding/Groq cost)
    cached_entry = _cache_get(question)
    if cached_entry is not None:
        done_payload = {**cached_entry, "cached": True}
        if wants_sse:
            def _cached_stream() -> Iterator[str]:
                yield _sse_event("status", {"stage": "searching", "message": "Searching the corpus..."})
                if cached_entry["answer"]:
                    yield _sse_event("token", {"text": cached_entry["answer"]})
                yield _sse_event("done", done_payload)

            return StreamingResponse(
                _cached_stream(),
                media_type="text/event-stream",
                headers=_sse_response_headers(),
            )
        return AskResponse(**done_payload)

    # 2. Retrieve diverse chunks (article pre-filter + named-case boost + per-source cap)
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

    # 3. RELEVANCE GATE (refuse without calling Groq; cache refusal)
    if (
        missing_article
        or not selected_chunks
        or (best_distance is not None and best_distance > MAX_DISTANCE)
    ):
        logger.info(
            f"Relevance gate triggered: question='{question}', "
            f"best_distance={best_distance}, missing_article={missing_article}"
        )
        refusal_payload = {
            "answer": REFUSAL_MESSAGE,
            "sources": [],
            "refused": True,
            "citations_valid": True,
            "best_distance": best_distance,
            "direct_article": False,
        }
        _cache_put(question, refusal_payload)
        done_payload = {**refusal_payload, "cached": False}
        if wants_sse:
            def _refusal_stream() -> Iterator[str]:
                yield _sse_event("status", {"stage": "searching", "message": "Searching the corpus..."})
                yield _sse_event("token", {"text": REFUSAL_MESSAGE})
                yield _sse_event("done", done_payload)

            return StreamingResponse(
                _refusal_stream(),
                media_type="text/event-stream",
                headers=_sse_response_headers(),
            )
        return AskResponse(**done_payload)

    # 4. Exact-article fast path (skip LLM completely when under MAX_DISTANCE)
    direct_payload = build_direct_article_result(question, selected_chunks, best_distance)
    if direct_payload is not None:
        _cache_put(question, direct_payload)
        done_payload = {**direct_payload, "cached": False}
        if wants_sse:
            def _direct_stream() -> Iterator[str]:
                yield _sse_event("status", {"stage": "searching", "message": "Searching the corpus..."})
                yield _sse_event("token", {"text": direct_payload["answer"]})
                yield _sse_event("done", done_payload)

            return StreamingResponse(
                _direct_stream(),
                media_type="text/event-stream",
                headers=_sse_response_headers(),
            )
        return AskResponse(**done_payload)

    # 5. Prepare numbered context blocks & acquire Groq slot immediately before generation
    sources = _build_source_items(selected_chunks)
    context_blocks = _build_context_blocks(sources)
    _acquire_groq_slot()

    if wants_sse:
        def _groq_sse_stream() -> Iterator[str]:
            parts: List[str] = []
            try:
                yield _sse_event("status", {"stage": "searching", "message": "Searching the corpus..."})
                yield _sse_event("status", {"stage": "writing", "message": "Writing the answer..."})
                for tok in stream_groq_answer(context_blocks, question):
                    parts.append(tok)
                    yield _sse_event("token", {"text": tok})

                answer = strip_thinking_tags("".join(parts))
                refused, citations_valid = evaluate_citations(answer, sources)
                result_payload = {
                    "answer": answer,
                    "sources": [] if refused else [s.model_dump() for s in sources],
                    "refused": refused,
                    "citations_valid": citations_valid,
                    "best_distance": best_distance,
                    "direct_article": False,
                }
                if citations_valid:
                    _cache_put(question, result_payload)
                yield _sse_event("done", {**result_payload, "cached": False})
            except Exception as e:
                code, detail = _map_groq_exception(e)
                yield _sse_event("error", {"status_code": code, "detail": detail})
            finally:
                _release_groq_slot()

        return StreamingResponse(
            _groq_sse_stream(),
            media_type="text/event-stream",
            headers=_sse_response_headers(),
        )

    # Non-SSE JSON fallback for plain REST callers
    try:
        answer = strip_thinking_tags("".join(stream_groq_answer(context_blocks, question)))
    except HTTPException:
        raise
    except Exception as e:
        code, detail = _map_groq_exception(e)
        raise HTTPException(status_code=code, detail=detail)
    finally:
        _release_groq_slot()

    refused, citations_valid = evaluate_citations(answer, sources)
    result_payload = {
        "answer": answer,
        "sources": [] if refused else [s.model_dump() for s in sources],
        "refused": refused,
        "citations_valid": citations_valid,
        "best_distance": best_distance,
        "direct_article": False,
    }
    if citations_valid:
        _cache_put(question, result_payload)

    return AskResponse(**result_payload, cached=False)


# Mount built React UI at "/" after API routes (/health, /ask) are registered
FRONTEND_DIST_DIR = BASE_DIR / "frontend" / "dist"
if FRONTEND_DIST_DIR.is_dir():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIST_DIR), html=True), name="ui")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("backend.main:app", host="127.0.0.1", port=8000, reload=True)
