#!/usr/bin/env python3
"""
backend/main.py

FastAPI app for LexIndia:
- CORS for FRONTEND_ORIGIN
- GET /health endpoint
- POST /ask taking {question: str}
- 20 requests per minute in-memory per-IP rate limit
- Relevance gate on Chroma vector distances (MAX_DISTANCE)
- Groq LLM completion with SYSTEM_PROMPT and context blocks
- Citation verification ([n])
- Clean 502/429 JSON error handling for Groq API errors
"""

import logging
import re
import time
from collections import defaultdict
from typing import Any, Dict, List, Optional

import chromadb
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import groq
from groq import Groq

from backend.config import (
    CHROMA_DB_DIR,
    COLLECTION_NAME,
    FRONTEND_ORIGIN,
    GROQ_API_KEY,
    GROQ_MODEL,
    MAX_DISTANCE,
    MAX_QUESTION_CHARS,
    TOP_K,
)
from backend.prompts import REFUSAL_MESSAGE, SYSTEM_PROMPT

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("lexindia")

# Initialize FastAPI app
app = FastAPI(
    title="LexIndia API",
    description="Legal QA API over Indian Constitution and Supreme Court Judgments",
    version="1.0.0",
)

# Configure CORS
origins = [
    FRONTEND_ORIGIN,
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=list(set(origins)),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Chroma collection handle
chroma_client: Optional[chromadb.PersistentClient] = None
collection: Optional[chromadb.Collection] = None


def get_collection() -> chromadb.Collection:
    """Lazily load persistent ChromaDB collection."""
    global chroma_client, collection
    if collection is None:
        if not CHROMA_DB_DIR.exists():
            raise RuntimeError(
                f"ChromaDB persistent store not found at {CHROMA_DB_DIR}. "
                "Please run 'python backend/ingest.py' first."
            )
        chroma_client = chromadb.PersistentClient(path=str(CHROMA_DB_DIR))
        collection = chroma_client.get_or_create_collection(name=COLLECTION_NAME)
    return collection


# In-memory per-IP rate limiting: 20 requests per minute
RATE_LIMIT_REQUESTS = 20
RATE_LIMIT_WINDOW_SECS = 60.0
ip_request_history: Dict[str, List[float]] = defaultdict(list)


def check_rate_limit(client_ip: str) -> None:
    """Enforces 20 requests per minute per IP."""
    now = time.time()
    cutoff = now - RATE_LIMIT_WINDOW_SECS
    history = [ts for ts in ip_request_history[client_ip] if ts > cutoff]
    if len(history) >= RATE_LIMIT_REQUESTS:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Rate limit exceeded. Maximum 20 requests per minute allowed.",
        )
    history.append(now)
    ip_request_history[client_ip] = history


# Case titles mapping for clean formatting
FULL_CASE_TITLES = {
    "k. s. puttaswamy": "Justice K. S. Puttaswamy (Retd.) v. Union of India",
    "k s puttaswamy": "Justice K. S. Puttaswamy (Retd.) v. Union of India",
    "maneka gandhi": "Maneka Gandhi v. Union of India",
    "navtej singh johar": "Navtej Singh Johar v. Union of India",
    "shreya singhal": "Shreya Singhal v. Union of India",
    "kesavananda bharati": "Kesavananda Bharati v. State of Kerala",
}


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
    else:
        case = meta.get("case_name", "Unknown Case")
        clean_key = re.sub(r"[_\-]+", " ", case).lower().strip()
        case_title = FULL_CASE_TITLES.get(clean_key, case)
        year = meta.get("year")
        page = meta.get("page")

        year_str = f" ({year})" if year and year != 0 else ""
        page_str = f", page {page}" if page is not None else ""
        return f"{case_title}{year_str}{page_str}"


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
    """Health check endpoint returning collection status and total chunks."""
    try:
        coll = get_collection()
        count = coll.count()
        return {
            "status": "ok",
            "collection": COLLECTION_NAME,
            "total_chunks": count,
        }
    except Exception as e:
        logger.error(f"Health check error: {e}")
        return {"status": "degraded", "error": str(e)}


@app.post("/ask", response_model=AskResponse)
async def ask_question(payload: AskRequest, request: Request):
    """
    POST /ask:
    a) Validate: strip question, reject empty or longer than MAX_QUESTION_CHARS with 400.
    b) Query Chroma for top TOP_K chunks including distances and metadata.
    c) RELEVANCE GATE: if no results or best distance > MAX_DISTANCE, return refusal without calling LLM.
    d) Build numbered context blocks.
    e) Call Groq SDK with SYSTEM_PROMPT.
    f) CITATION CHECK: verify [n] numbers from answer; check validity.
    g) Return {answer, sources: [{id, title, text, metadata}], refused, citations_valid}.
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

    # b) Query Chroma collection
    try:
        coll = get_collection()
        results = coll.query(
            query_texts=[question],
            n_results=TOP_K,
            include=["documents", "metadatas", "distances"],
        )
    except Exception as e:
        logger.error(f"ChromaDB query error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Vector search failed: {str(e)}",
        )

    doc_ids = results.get("ids", [[]])[0]
    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    best_distance = distances[0] if distances else None
    logger.info(
        f"Query: '{question}' | Best distance: {best_distance} (Threshold: {MAX_DISTANCE})"
    )

    # c) RELEVANCE GATE
    if not documents or best_distance is None or best_distance > MAX_DISTANCE:
        logger.info(
            f"Relevance gate triggered: question='{question}', best_distance={best_distance}"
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

    for idx, (doc_id, doc_text, meta) in enumerate(
        zip(doc_ids, documents, metadatas), start=1
    ):
        meta_dict = meta if isinstance(meta, dict) else {}
        title = format_source_title(meta_dict)

        # Numbered context block format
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

    # e) Call Groq with official SDK
    try:
        client = Groq(api_key=GROQ_API_KEY)
        try:
            response = client.chat.completions.create(
                model=GROQ_MODEL,
                temperature=0,
                max_tokens=1000,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": f"Context passages:\n{context_blocks}\n\nQuestion: {question}",
                    },
                ],
            )
            raw_answer = response.choices[0].message.content or ""
        except groq.APIError as e:
            if "model_not_found" in str(e).lower() and GROQ_MODEL != "qwen/qwen3.8-27b":
                logger.info(
                    f"Configured model '{GROQ_MODEL}' not found for this key. "
                    "Trying available fallback model 'qwen/qwen3.8-27b'..."
                )
                response = client.chat.completions.create(
                    model="qwen/qwen3.8-27b",
                    temperature=0,
                    max_tokens=1000,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {
                            "role": "user",
                            "content": f"Context passages:\n{context_blocks}\n\nQuestion: {question}",
                        },
                    ],
                )
                raw_answer = response.choices[0].message.content or ""
            else:
                raise
        answer = raw_answer.strip()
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

    # f) CITATION CHECK
    cited_nums = [int(n) for n in re.findall(r"\[(\d+)\]", answer)]
    valid_source_indices = set(range(1, len(all_candidate_sources) + 1))

    is_refusal = (
        answer == REFUSAL_MESSAGE
        or REFUSAL_MESSAGE.lower() in answer.lower()
        or "don't have enough information in my sources" in answer.lower()
    )

    citations_valid = True

    # If any cited number is not in returned sources, set citations_valid=false
    invalid_citations = [n for n in cited_nums if n not in valid_source_indices]
    if invalid_citations:
        citations_valid = False
        logger.warning(
            f"Answer cited invalid source numbers: {invalid_citations}. "
            f"Valid range is 1..{len(all_candidate_sources)}"
        )

    # If answer has no citations and is not the refusal message, set citations_valid=false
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


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("backend.main:app", host="127.0.0.1", port=8000, reload=True)
