#!/usr/bin/env python3
"""
backend/test_invalid_citation_ui.py

Playwright UI test verifying that when /ask returns citations_valid=false,
the frontend visibly renders:
- the "Invalid / Missing Citation" status badge
- the "Unverified citation detected:" warning alert banner
- red, disabled [n!] markers for out-of-range citations (while keeping valid [1] clickable)
- saves a screenshot to test_results/invalid_citation_ui.png

Run with:
    .venv/bin/pytest backend/test_invalid_citation_ui.py -v
"""

import os
import re
import socket
import subprocess
import time
import urllib.request
from pathlib import Path

import pytest
from playwright.sync_api import Route, expect, sync_playwright

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"
SCREENSHOT_PATH = BASE_DIR / "test_results" / "invalid_citation_ui.png"


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _wait_for_url(url: str, timeout: float = 15.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:
                if resp.status < 500:
                    return
        except Exception:
            time.sleep(0.25)
    raise RuntimeError(f"Frontend server did not start at {url} within {timeout}s")


@pytest.fixture(scope="module")
def frontend_url():
    """Uses FRONTEND_URL if set; otherwise spawns `vite dev` on a free port."""
    override = os.getenv("FRONTEND_URL")
    if override:
        yield override.rstrip("/")
        return

    port = _find_free_port()
    url = f"http://127.0.0.1:{port}"
    proc = subprocess.Popen(
        ["npm", "run", "dev", "--", "--host", "127.0.0.1", "--port", str(port), "--strictPort"],
        cwd=str(FRONTEND_DIR),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    try:
        _wait_for_url(url)
        yield url
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


def _parse_rgb(color_str: str) -> tuple[int, int, int]:
    nums = [int(n) for n in re.findall(r"\d+", color_str)[:3]]
    assert len(nums) == 3, f"Could not parse RGB color from {color_str!r}"
    return nums[0], nums[1], nums[2]


def test_invalid_citation_ui_renders_badge_banner_and_red_markers(frontend_url):
    SCREENSHOT_PATH.parent.mkdir(parents=True, exist_ok=True)
    intercepted = {"called": False}

    mock_payload = {
        "answer": (
            "Article 32 guarantees the right to move the Supreme Court for enforcement of "
            "fundamental rights [1]. A hallucinated claim cites a missing passage [99] "
            "and another nonexistent source [42]."
        ),
        "sources": [
            {
                "id": "constitution_art_32",
                "title": "Article 32 - Remedies for enforcement of rights conferred by this Part",
                "text": (
                    "32. Remedies for enforcement of rights conferred by this Part.—"
                    "(1) The right to move the Supreme Court by appropriate proceedings for the "
                    "enforcement of the rights conferred by this Part is guaranteed."
                ),
                "metadata": {
                    "type": "constitution",
                    "article_number": "32",
                    "article_title": "Remedies for enforcement of rights conferred by this Part",
                },
                "citation_number": 1,
            }
        ],
        "refused": False,
        "citations_valid": False,
        "best_distance": 0.74,
    }

    def handle_ask(route: Route) -> None:
        if route.request.method == "OPTIONS":
            route.fulfill(
                status=204,
                headers={
                    "Access-Control-Allow-Origin": "*",
                    "Access-Control-Allow-Methods": "POST, OPTIONS",
                    "Access-Control-Allow-Headers": "Content-Type",
                },
            )
            return

        intercepted["called"] = True
        route.fulfill(
            status=200,
            headers={
                "Access-Control-Allow-Origin": "*",
                "Content-Type": "application/json",
            },
            json=mock_payload,
        )

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        try:
            page = browser.new_page(viewport={"width": 1280, "height": 900})
            page.route("**/ask", handle_ask)

            page.goto(frontend_url, wait_until="networkidle")

            textarea = page.locator("textarea")
            textarea.fill("What is Article 32?")
            page.get_by_role("button", name="Send question").click()

            # 1. Invalid citation status badge
            badge = page.get_by_role("status")
            expect(badge).to_be_visible()
            expect(badge).to_contain_text("Invalid / Missing Citation")

            # Verified badge must NOT appear
            expect(page.get_by_text("Verified Citations")).to_have_count(0)

            # 2. Warning alert banner
            banner = page.get_by_role("alert")
            expect(banner).to_be_visible()
            expect(banner).to_contain_text("Unverified citation detected:")

            # 3. Red disabled [n!] markers for invalid citations [99] and [42]
            for bad_num in (99, 42):
                marker = page.get_by_role("button", name=f"Invalid citation {bad_num}: not found in retrieved sources")
                expect(marker).to_be_visible()
                expect(marker).to_have_text(f"[{bad_num}!]")
                expect(marker).to_be_disabled()
                fg = marker.evaluate("el => getComputedStyle(el).color")
                r, g, b = _parse_rgb(fg)
                assert r > g and r > b, f"Expected red text for [{bad_num}!], got {fg}"

            # 4. Valid citation [1] remains enabled and clickable
            valid_marker = page.get_by_role("button", name=re.compile(r"^View source 1:"))
            expect(valid_marker).to_be_visible()
            expect(valid_marker).to_have_text("[1]")
            expect(valid_marker).to_be_enabled()

            # 5. Save screenshot of the rendered invalid-citation state
            page.screenshot(path=str(SCREENSHOT_PATH), full_page=True)
        finally:
            browser.close()

    assert intercepted["called"], "Expected Playwright route intercept for /ask to be called"
    assert SCREENSHOT_PATH.exists() and SCREENSHOT_PATH.stat().st_size > 0, (
        f"Expected screenshot saved at {SCREENSHOT_PATH}"
    )
