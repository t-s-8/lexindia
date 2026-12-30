#!/usr/bin/env python3
"""
backend/test_ask.py

Real pytest test suite for LexIndia:
- 5 article-number questions (assert exact article is in top 3 sources)
- 5 doctrine questions (assert expected landmark case is in top 3 sources)
- Additional canary article checks (19, 226, 356)
- Off-topic refusal via relevance gate (no LLM call)
- Non-existent article refusal (Article 500)
- Per-source diversity cap (no single document exceeds MAX_CHUNKS_PER_SOURCE)
- Constitution ingest count & canary assertions (extracted == indexed, >= 448)
- /health returns 200 when healthy and 503 when degraded
- End-to-end live /ask checks for Article 32 and Right to Privacy (Puttaswamy)
- Invalid citation detection logic

Run with:
    pytest backend/test_ask.py -v
"""

import json
from collections import Counter
from datetime import datetime, timezone
import time
from unittest.mock import MagicMock, patch

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from backend import main as main_mod
from backend.config import (
    CANARY_ARTICLES,
    MAX_CHUNKS_PER_SOURCE,
    MAX_DISTANCE,
    MIN_CONSTITUTION_ARTICLES,
    TOP_K,
)
from backend.ingest import (
    CONSTITUTION_PDF,
    assert_constitution_articles,
    extract_constitution_articles,
)
from backend.main import app, extract_article_numbers, get_collection, get_source_key, retrieve_sources

client = TestClient(app)


@pytest.fixture(autouse=True)
def _reset_rate_and_quota_state():
    """Keep per-IP, daily, in-flight, and LRU cache isolated per test."""
    main_mod.ip_request_history.clear()
    main_mod.answer_cache.clear()
    main_mod.daily_groq_date = None
    main_mod.daily_groq_count = 0
    main_mod.in_flight_groq_calls = 0
    yield
    main_mod.ip_request_history.clear()
    main_mod.answer_cache.clear()
    main_mod.daily_groq_date = None
    main_mod.daily_groq_count = 0
    main_mod.in_flight_groq_calls = 0


def _parse_sse_events(body: str):
    events = []
    for block in body.strip().split("\n\n"):
        if not block.strip():
            continue
        event_name = "message"
        data_lines = []
        for line in block.splitlines():
            if line.startswith("event:"):
                event_name = line[6:].strip()
            elif line.startswith("data:"):
                data_lines.append(line[5:].strip())
        if data_lines:
            events.append((event_name, json.loads("\n".join(data_lines))))
    return events


# ---------------------------------------------------------------------------
# 10-question sheet: 5 article questions + 5 doctrine questions
# ---------------------------------------------------------------------------

ARTICLE_QUESTIONS = [
    ("What is Article 32?", "32"),
    ("What is Article 14?", "14"),
    ("What is Article 21?", "21"),
    ("What does Article 368 provide?", "368"),
    ("What is Article 370?", "370"),
]

EXTRA_ARTICLE_QUESTIONS = [
    ("What is Article 19?", "19"),
    ("What is Article 226?", "226"),
    ("What is Article 356?", "356"),
]

DOCTRINE_QUESTIONS = [
    ("Is the right to privacy a fundamental right?", "puttaswamy"),
    ("What is the basic structure doctrine limiting Parliament's amending power?", "kesavananda"),
    ("What principles did Maneka Gandhi v. Union of India establish for Article 21?", "maneka"),
    ("How did the Supreme Court rule on Section 66A of the IT Act in Shreya Singhal?", "shreya"),
    ("How did Navtej Singh Johar rule on Section 377 IPC?", "navtej"),
]


def _source_labels(chunks):
    labels = []
    for _id, _doc, meta, _dist in chunks:
        if meta.get("type") == "constitution":
            labels.append(f"article:{meta.get('article_number')}")
        else:
            labels.append(str(meta.get("case_name", "")).lower())
    return labels


@pytest.mark.parametrize("question,expected_article", ARTICLE_QUESTIONS + EXTRA_ARTICLE_QUESTIONS)
def test_article_question_returns_exact_article_in_top_3(question, expected_article):
    coll = get_collection()
    chunks, best_distance, missing = retrieve_sources(coll, question, top_k=TOP_K)

    assert not missing, f"Expected article {expected_article} to exist in index"
    assert chunks, f"No chunks returned for '{question}'"
    assert best_distance is None or best_distance <= MAX_DISTANCE, (
        f"Expected '{question}' to be an exact Article match (None) or pass MAX_DISTANCE={MAX_DISTANCE}, got {best_distance}"
    )

    top3_articles = [
        str(meta.get("article_number"))
        for _id, _doc, meta, _dist in chunks[:3]
        if meta.get("type") == "constitution"
    ]
    assert expected_article in top3_articles, (
        f"Article {expected_article} not in top 3 for '{question}'. Got: {_source_labels(chunks[:3])}"
    )


@pytest.mark.parametrize("question,expected_case_substr", DOCTRINE_QUESTIONS)
def test_doctrine_question_returns_expected_case_in_top_3(question, expected_case_substr):
    coll = get_collection()
    chunks, best_distance, missing = retrieve_sources(coll, question, top_k=TOP_K)

    assert not missing
    assert chunks, f"No chunks returned for '{question}'"
    assert best_distance is not None and best_distance <= MAX_DISTANCE, (
        f"Expected '{question}' to pass MAX_DISTANCE={MAX_DISTANCE}, got {best_distance}"
    )

    top3_cases = [
        str(meta.get("case_name", "")).lower()
        for _id, _doc, meta, _dist in chunks[:3]
        if meta.get("type") == "judgment"
    ]
    assert any(expected_case_substr in c for c in top3_cases), (
        f"Expected '{expected_case_substr}' in top 3 for '{question}'. Got: {_source_labels(chunks[:3])}"
    )


@pytest.mark.parametrize(
    "question",
    [q for q, _ in ARTICLE_QUESTIONS] + [q for q, _ in DOCTRINE_QUESTIONS],
)
def test_per_source_cap_prevents_single_document_monopoly(question):
    coll = get_collection()
    chunks, _dist, _missing = retrieve_sources(coll, question, top_k=TOP_K)
    counts = Counter(get_source_key(meta) for _id, _doc, meta, _dist in chunks)
    for source_key, count in counts.items():
        assert count <= MAX_CHUNKS_PER_SOURCE, (
            f"Source '{source_key}' contributed {count} chunks (> {MAX_CHUNKS_PER_SOURCE}) for '{question}'"
        )


def test_extract_article_numbers_does_not_confuse_sections_or_years():
    assert extract_article_numbers("What is Article 32?") == ["32"]
    assert extract_article_numbers("Compare Articles 14, 19 and 21") == ["14", "19", "21"]
    assert extract_article_numbers("Explain Art. 21A") == ["21A"]
    assert extract_article_numbers("How did Shreya Singhal rule on Section 66A in 2015?") == []
    assert extract_article_numbers("Who won the 2011 Cricket World Cup?") == []


def test_constitution_index_has_all_canary_articles_and_min_count():
    coll = get_collection()
    stored = coll.get(where={"type": "constitution"}, include=["metadatas"])
    indexed = [str(m.get("article_number", "")) for m in (stored.get("metadatas") or [])]
    extracted = [art_num for art_num, _, _ in extract_constitution_articles(CONSTITUTION_PDF)]

    assert_constitution_articles(
        extracted_numbers=extracted,
        indexed_numbers=indexed,
        min_articles=MIN_CONSTITUTION_ARTICLES,
        canary_articles=CANARY_ARTICLES,
    )

    # Confirm validator actually fails loudly on missing canary articles
    with pytest.raises(AssertionError, match="368"):
        assert_constitution_articles(
            extracted_numbers=[a for a in extracted if a != "368"],
            min_articles=MIN_CONSTITUTION_ARTICLES,
            canary_articles=CANARY_ARTICLES,
        )


def test_health_ok_and_degraded_returns_503():
    ok_res = client.get("/health")
    assert ok_res.status_code == 200
    body = ok_res.json()
    assert body["status"] == "ok"
    assert body["total_chunks"] > 0

    with patch.dict("os.environ", {"GROQ_API_KEY": ""}, clear=False):
        deg_key = client.get("/health")
        assert deg_key.status_code == 503
        assert deg_key.json()["status"] == "degraded"

    empty_coll = MagicMock()
    empty_coll.count.return_value = 0
    with patch.object(main_mod, "get_collection", return_value=empty_coll):
        deg_empty = client.get("/health")
        assert deg_empty.status_code == 503
        assert deg_empty.json()["status"] == "degraded"


def test_off_topic_question_is_refused_via_gate():
    res = client.post("/ask", json={"question": "Who won the 2011 Cricket World Cup?"})
    assert res.status_code == 200
    data = res.json()
    assert data["refused"] is True
    assert data["sources"] == []
    assert data["best_distance"] is not None and data["best_distance"] > MAX_DISTANCE


def test_nonexistent_article_500_is_refused():
    res = client.post("/ask", json={"question": "What does Article 500 of the Constitution say?"})
    assert res.status_code == 200
    data = res.json()
    assert data["refused"] is True
    assert data["sources"] == []


def test_invalid_citation_sets_citations_valid_false():
    with patch.object(
        main_mod,
        "stream_groq_answer",
        return_value=iter(["Basic structure limits amending power [99]."]),
    ):
        res = client.post("/ask", json={"question": "What is the basic structure doctrine?"})

    assert res.status_code == 200
    data = res.json()
    assert data["refused"] is False
    assert data["citations_valid"] is False
    # Invalid citations must NOT be cached
    assert main_mod._cache_get("What is the basic structure doctrine?") is None


def test_direct_article_skips_groq_and_returns_source_card():
    with patch.object(main_mod, "stream_groq_answer") as mock_stream:
        res = client.post("/ask", json={"question": "What is Article 32?"})
    assert res.status_code == 200
    data = res.json()
    assert data["refused"] is False
    assert data["citations_valid"] is True
    assert data["direct_article"] is True
    assert data["sources"][0]["metadata"]["article_number"] == "32"
    assert "[1]" in data["answer"]
    mock_stream.assert_not_called()
    assert main_mod.daily_groq_count == 0


def test_lru_cache_hit_and_eviction():
    # First call populates cache without hitting Groq (exact article)
    r1 = client.post("/ask", json={"question": "What is Article 21?"})
    assert r1.status_code == 200
    assert r1.json()["cached"] is False

    # Normalized repeat hits cache immediately
    r2 = client.post("/ask", json={"question": "  what is article 21  "})
    assert r2.status_code == 200
    assert r2.json()["cached"] is True
    assert r2.json()["answer"] == r1.json()["answer"]

    # Eviction caps cache at ANSWER_CACHE_MAX (50)
    main_mod.answer_cache.clear()
    for i in range(main_mod.ANSWER_CACHE_MAX + 5):
        main_mod._cache_put(f"question {i}", {"answer": str(i)})
    assert len(main_mod.answer_cache) == main_mod.ANSWER_CACHE_MAX
    assert main_mod._cache_get("question 0") is None
    assert main_mod._cache_get(f"question {main_mod.ANSWER_CACHE_MAX + 4}") is not None


def test_sse_stream_emits_status_tokens_and_done():
    with patch.object(
        main_mod,
        "stream_groq_answer",
        return_value=iter(["Basic ", "structure ", "doctrine [1]."]),
    ):
        res = client.post(
            "/ask",
            json={"question": "What is the basic structure doctrine?"},
            headers={"Accept": "text/event-stream"},
        )
    assert res.status_code == 200
    assert "text/event-stream" in res.headers.get("content-type", "")
    events = _parse_sse_events(res.text)
    stages = [d.get("stage") for name, d in events if name == "status"]
    tokens = [d.get("text") for name, d in events if name == "token"]
    dones = [d for name, d in events if name == "done"]
    assert stages == ["searching", "writing"]
    assert "".join(tokens) == "Basic structure doctrine [1]."
    assert len(dones) == 1
    assert dones[0]["citations_valid"] is True
    assert dones[0]["sources"]


def test_stream_groq_answer_strips_split_think_tags():
    def _make_chunk(text):
        c = MagicMock()
        c.choices = [MagicMock()]
        c.choices[0].delta.content = text
        return c

    fake_client = MagicMock()
    fake_client.chat.completions.create.return_value = iter([
        _make_chunk("<thi"),
        _make_chunk("nk>secret reasoning"),
        _make_chunk("</think>Visible answer [1]."),
    ])
    with patch.object(main_mod, "Groq", return_value=fake_client):
        out = "".join(main_mod.stream_groq_answer("ctx", "q"))
    assert out == "Visible answer [1]."


def test_per_ip_rate_limit_enforces_5_per_minute_and_prunes_empty_ips():
    main_mod.ip_request_history["stale.ip"] = [time.time() - main_mod.RATE_LIMIT_WINDOW_SECS - 10]

    for _ in range(main_mod.RATE_LIMIT_REQUESTS):
        main_mod.check_rate_limit("1.2.3.4")

    assert "stale.ip" not in main_mod.ip_request_history
    assert len(main_mod.ip_request_history["1.2.3.4"]) == 5

    with pytest.raises(HTTPException) as exc:
        main_mod.check_rate_limit("1.2.3.4")
    assert exc.value.status_code == 429
    assert exc.value.headers.get("Retry-After")


def test_daily_groq_limit_returns_429_with_retry_after_and_skips_refusals():
    # Relevance-gate refusal must NOT increment daily counter
    res_refused = client.post("/ask", json={"question": "Who won the 2011 Cricket World Cup?"})
    assert res_refused.status_code == 200
    assert res_refused.json()["refused"] is True
    assert main_mod.daily_groq_count == 0

    # At limit (80), non-cached doctrine /ask returns 429 with Retry-After and does not call Groq
    main_mod.daily_groq_date = datetime.now(timezone.utc).date()
    main_mod.daily_groq_count = main_mod.DAILY_GROQ_LIMIT
    with patch.object(main_mod, "stream_groq_answer") as mock_stream:
        res_limited = client.post("/ask", json={"question": "What is the basic structure doctrine?"})
    assert res_limited.status_code == 429
    assert int(res_limited.headers.get("Retry-After", "0")) >= 1
    mock_stream.assert_not_called()


def test_in_flight_groq_cap_returns_429_above_one():
    main_mod.in_flight_groq_calls = 1
    with patch.object(main_mod, "stream_groq_answer") as mock_stream:
        res_busy = client.post("/ask", json={"question": "What is the basic structure doctrine?"})
    assert res_busy.status_code == 429
    assert int(res_busy.headers.get("Retry-After", "0")) >= 1
    mock_stream.assert_not_called()


def test_static_ui_served_at_root():
    if not main_mod.FRONTEND_DIST_DIR.is_dir():
        pytest.skip("frontend/dist not built")
    res = client.get("/")
    assert res.status_code == 200
    assert "LexIndia" in res.text


def test_struck_down_post_check_flags_omitted_invalidation():
    minerva_src = main_mod.SourceItem(
        id="judg_minerva_mills_p17_c23",
        title="Minerva Mills Ltd. v. Union of India (1980), page 17",
        text=(
            "Clause 4 of Article 368 is beyond the amending power of Parliament "
            "and must be struck down as such."
        ),
        metadata={"type": "judgment", "case_name": "Minerva Mills", "year": 1980, "page": 17},
        citation_number=1,
    )
    art32_src = main_mod.SourceItem(
        id="constitution_art_32",
        title="Article 32 - Remedies for enforcement of rights conferred by this Part",
        text="The right to move the Supreme Court is guaranteed.",
        metadata={"type": "constitution", "article_number": "32"},
        citation_number=2,
    )

    # Answer mentions Clause 4 of Article 368 without saying invalid/struck down/unconstitutional
    refused, valid = main_mod.evaluate_citations(
        "Clause (4) of Article 368 bars judicial review of constitutional amendments [1].",
        [minerva_src],
    )
    assert refused is False
    assert valid is False

    # Answer explicitly says struck down -> valid
    refused, valid = main_mod.evaluate_citations(
        "Clause (4) of Article 368 was struck down in Minerva Mills [1].",
        [minerva_src],
    )
    assert refused is False
    assert valid is True

    # Unrelated Article 32 answer must NOT false-positive
    refused, valid = main_mod.evaluate_citations(
        "Article 32 guarantees the right to move the Supreme Court [2].",
        [minerva_src, art32_src],
    )
    assert refused is False
    assert valid is True


def test_regression_article_368_mentions_minerva_mills_strike_down():
    res = client.post("/ask", json={"question": "What is Article 368?"})
    assert res.status_code == 200, res.text
    data = res.json()
    low = data["answer"].lower()
    assert data["refused"] is False
    assert data["citations_valid"] is True
    assert "minerva mills" in low, data["answer"]
    assert ("clause 4" in low or "clause (4)" in low) and ("clause 5" in low or "clause (5)" in low), data["answer"]
    assert any(k in low for k in ("struck down", "invalid", "unconstitutional")), data["answer"]


def test_regression_bommai_does_not_assert_blanket_rule():
    res = client.post(
        "/ask",
        json={"question": "What did S.R. Bommai hold about President's Rule under Article 356?"},
    )
    assert res.status_code == 200, res.text
    data = res.json()
    low = data["answer"].lower()
    assert data["refused"] is False
    assert data["citations_valid"] is True
    assert "bommai" in low, data["answer"]
    assert "always valid" not in low and "always unconstitutional" not in low, data["answer"]
    assert any(
        k in low
        for k in (
            "specific opinion",
            "cited passage",
            "excerpt",
            "multi-opinion",
            "other opinions",
            "specific proclamation",
            "specific rulings",
            "narrow facts",
            "particular",
        )
    ), f"Expected qualified scope in S.R. Bommai answer, got:\n{data['answer']}"


def test_regression_article_32_does_not_restrict_to_citizens():
    res = client.post("/ask", json={"question": "What is Article 32?"})
    assert res.status_code == 200, res.text
    data = res.json()
    assert data["refused"] is False
    assert data["citations_valid"] is True
    assert "citizen" not in data["answer"].lower(), data["answer"]


def test_live_ask_article_32_returns_article_32_cited():
    res = client.post("/ask", json={"question": "What is Article 32?"})
    assert res.status_code == 200, res.text
    data = res.json()
    assert data["refused"] is False
    assert data["citations_valid"] is True
    assert data["sources"], "Expected clickable source cards"
    assert any(
        s.get("metadata", {}).get("type") == "constitution"
        and str(s.get("metadata", {}).get("article_number")) == "32"
        for s in data["sources"][:3]
    ), f"Article 32 missing from top 3 sources: {[s['title'] for s in data['sources'][:3]]}"


def test_live_ask_privacy_returns_puttaswamy_cited():
    res = client.post("/ask", json={"question": "Is the right to privacy a fundamental right?"})
    assert res.status_code == 200, res.text
    data = res.json()
    assert data["refused"] is False
    assert data["citations_valid"] is True
    assert data["sources"], "Expected clickable source cards"
    assert any(
        "puttaswamy" in s.get("title", "").lower()
        for s in data["sources"][:3]
    ), f"Puttaswamy missing from top 3 sources: {[s['title'] for s in data['sources'][:3]]}"
