#!/usr/bin/env python3
"""
backend/test_ask.py

Test script for LexIndia /ask endpoint.
Sends 3 test questions to /ask and prints:
- Question
- Best distance
- Refused flag
- Citations valid flag
- Answer text
- Sources cited

Test Cases:
1. 'Is the right to privacy a fundamental right?' -> Should answer, with citations.
2. 'What does Article 500 of the Constitution say?' -> Should refuse / say not enough information.
3. 'Who won the 2011 Cricket World Cup?' -> Must refuse via the relevance gate (best distance > MAX_DISTANCE).
"""

import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

# Add project root to sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

SERVER_URL = os.getenv("API_URL", "http://127.0.0.1:8000/ask")

QUESTIONS = [
    {
        "question": "Is the right to privacy a fundamental right?",
        "expected": "Should answer with citations to Puttaswamy / Article 21",
    },
    {
        "question": "What does Article 500 of the Constitution say?",
        "expected": "Should refuse / say not enough information in sources",
    },
    {
        "question": "Who won the 2011 Cricket World Cup?",
        "expected": "Must refuse via the relevance gate without calling LLM",
    },
]


def send_request(question: str) -> dict:
    """
    Sends question to /ask endpoint.
    Attempts HTTP call to running server first, falling back to FastAPI TestClient
    if the server is not running on port 8000.
    """
    payload = json.dumps({"question": question}).encode("utf-8")
    req = urllib.request.Request(
        SERVER_URL,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return data
    except urllib.error.URLError:
        # Server is not running on SERVER_URL; fallback to FastAPI TestClient in-process
        from fastapi.testclient import TestClient
        from backend.main import app

        client = TestClient(app)
        res = client.post("/ask", json={"question": question})
        if res.status_code == 200:
            return res.json()
        else:
            return {
                "error": True,
                "status_code": res.status_code,
                "detail": res.json().get("detail", res.text),
            }
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8")
        try:
            return {"error": True, "status_code": e.code, "detail": json.loads(err_body)}
        except Exception:
            return {"error": True, "status_code": e.code, "detail": err_body}


def main():
    print("=" * 72)
    print("                 LEXINDIA /ask ENDPOINT TEST SUITE")
    print("=" * 72)

    for i, item in enumerate(QUESTIONS, 1):
        q = item["question"]
        expected = item["expected"]

        print(f"\n--- [Test {i}/3] ---")
        print(f"Question:        \"{q}\"")
        print(f"Expected:        {expected}")

        result = send_request(q)

        if result.get("error"):
            print(f"Status Code:     {result.get('status_code')}")
            print(f"Error Detail:    {result.get('detail')}")
            continue

        answer = result.get("answer", "")
        refused = result.get("refused")
        citations_valid = result.get("citations_valid")
        best_dist = result.get("best_distance")
        sources = result.get("sources", [])

        dist_str = f"{best_dist:.4f}" if isinstance(best_dist, (int, float)) else "N/A"
        print(f"Best Distance:   {dist_str}")
        print(f"Refused Flag:    {refused}")
        print(f"Citations Valid: {citations_valid}")
        print(f"Sources Count:   {len(sources)}")
        if sources:
            for s_idx, s in enumerate(sources, 1):
                print(f"   [{s_idx}] {s.get('title')}")
        print(f"Answer:\n{answer}")

    print("\n" + "=" * 72)
    print("                 TEST SUITE RUN FINISHED")
    print("=" * 72)


if __name__ == "__main__":
    main()
