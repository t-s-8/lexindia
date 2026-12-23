#!/usr/bin/env python3
"""
backend/ingest.py

Ingests Indian legal corpus into ChromaDB:
1. Constitution of India:
   - Reads data/constitution.pdf using PyMuPDF.
   - Cleans Wingdings/Private-Use glyphs and inline footnote markers.
   - Splits into one chunk per Article using regex patterns like
     '21. Protection of life and personal liberty' or
     '368. 1[Power of Parliament to amend the Constitution...'
   - Stores metadata: {type: 'constitution', article_number, article_title}.
   - Splits any Article over 500 words into sub-chunks with identical metadata.
   - Asserts >= MIN_CONSTITUTION_ARTICLES, all CANARY_ARTICLES present, and
     extracted article headings equal indexed article headings.
2. Landmark Judgments:
   - Reads every PDF in data/judgments/ (or data/judgements/).
   - Strips running headers, footers, and page numbers.
   - Splits into chunks of ~300 to 500 words on paragraph boundaries (never mid-paragraph).
   - Stores metadata: {type: 'judgment', case_name, year, page}.
   - Loads case metadata from data/manifest.json when present.
3. Persistent Vector Store:
   - Stores chunks in persistent ChromaDB at backend/chroma_db.
   - Uses Chroma's default embedding function (all-MiniLM-L6-v2 via ONNX).
   - Safe to re-run without duplicates (deterministic IDs with upsert).
4. Reporting:
   - Prints chunk count breakdown, Constitution ratio, and 5 random samples.
"""

import json
import random
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import chromadb
import pymupdf

from backend.config import (
    CANARY_ARTICLES,
    CHROMA_DB_DIR,
    COLLECTION_NAME,
    DATA_DIR,
    MANIFEST_PATH,
    MIN_CONSTITUTION_ARTICLES,
)

CONSTITUTION_PDF = DATA_DIR / "constitution.pdf"

# Fallback mapping for landmark cases if manifest.json lacks an entry
KNOWN_CASE_METADATA = {
    "puttaswamy": ("K. S. Puttaswamy", 2017),
    "maneka": ("Maneka Gandhi", 1978),
    "navtej": ("Navtej Singh Johar", 2018),
    "shreya": ("Shreya Singhal", 2015),
    "kesavananda": ("Kesavananda Bharati", 1973),
    "gopalan": ("A. K. Gopalan", 1950),
    "indira": ("Indira Nehru Gandhi", 1975),
    "minerva": ("Minerva Mills", 1980),
    "sawhney": ("Indra Sawhney", 1992),
    "bommai": ("S. R. Bommai", 1994),
    "anuradha": ("Anuradha Bhasin", 2020),
}

DISALLOWED_STARTS = (
    "subs",
    "ins",
    "omitted",
    "added",
    "the words",
    "certain words",
    "see ",
    "cl.",
    "cls",
    "proviso",
    "clause",
    "the first proviso",
    "the bracket",
    "the entry",
    "in exercise of",
    "art.",
    "arts.",
    "the word",
)


@lru_cache(maxsize=1)
def load_manifest_judgments() -> Dict[str, Tuple[str, Optional[int]]]:
    """Loads filename -> (case_name, year) mapping from data/manifest.json."""
    mapping: Dict[str, Tuple[str, Optional[int]]] = {}
    if not MANIFEST_PATH.exists():
        return mapping
    data = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    for entry in data.get("sources", []):
        if entry.get("type") == "judgment" and entry.get("filename"):
            fname = Path(entry["filename"]).name.lower()
            case_name = entry.get("case_name") or entry.get("display_title") or Path(fname).stem
            year = entry.get("year")
            mapping[fname] = (case_name, int(year) if year else None)
    return mapping


def clean_constitution_page(page: pymupdf.Page) -> str:
    """
    Cleans a page of constitution.pdf by removing running headers,
    page numbers, bottom editorial footnotes, and Wingdings/PUA glyphs.
    """
    blocks = page.get_text("blocks")
    # Sort blocks vertically, then horizontally
    blocks = sorted(blocks, key=lambda b: (b[1], b[0]))
    clean_lines = []
    page_height = page.rect.height

    for b in blocks:
        text = b[4].strip()
        y0 = b[1]
        if not text:
            continue

        # Filter top running header: within top 100pt
        if y0 < 100:
            if "THE CONSTITUTION OF INDIA" in text or "(Part " in text or text.isdigit():
                continue

        # Filter bottom footnotes: bottom 30% of page starting with numbers/asterisks
        if y0 > page_height * 0.70:
            if re.match(
                r"^(?:\d+|\*+|\*+\[\d+\])\.?\s*(?:Subs\.|Ins\.|Added|Omitted|The words|Certain words|Cl\.|Art\.|w\.e\.f\.)",
                text,
                re.IGNORECASE,
            ):
                continue
            if (
                "w.e.f." in text
                or "Amendment) Act" in text
                or "s. 2" in text
                or "s. 3" in text
                or "s. 4" in text
            ):
                continue

        # Strip Wingdings / Private Use Area glyphs (e.g., \uf02a before Art. 370)
        cleaned = re.sub(r"[\uf000-\uf0ff]", "", b[4])
        clean_lines.append(cleaned)

    return "\n".join(clean_lines)


def split_text_into_subchunks(text: str, max_words: int = 500) -> List[str]:
    """
    Splits text over max_words into sub-chunks while respecting
    clause and paragraph boundaries. If an individual paragraph exceeds
    max_words, it splits on sentence boundaries.
    """
    words = text.split()
    if len(words) <= max_words:
        return [text]

    # Split by double newline or clause markers (e.g. (1), (2), (a), (b))
    paragraphs = re.split(r"\n\s*\n|(?=\n\s*\(\d+\))", text)
    chunks: List[str] = []
    curr_paras: List[str] = []
    curr_words = 0

    for p in paragraphs:
        p = p.strip()
        if not p:
            continue
        p_len = len(p.split())
        if curr_words + p_len <= max_words:
            curr_paras.append(p)
            curr_words += p_len
        else:
            if curr_paras:
                chunks.append("\n\n".join(curr_paras))
                curr_paras = []
                curr_words = 0

            # If a single paragraph exceeds max_words, break by sentences
            if p_len > max_words:
                sentences = re.split(r"(?<=[.!?])\s+", p)
                s_chunk: List[str] = []
                s_words = 0
                for s in sentences:
                    s_len = len(s.split())
                    if s_words + s_len <= max_words:
                        s_chunk.append(s)
                        s_words += s_len
                    else:
                        if s_chunk:
                            chunks.append(" ".join(s_chunk))
                        s_chunk = [s]
                        s_words = s_len
                if s_chunk:
                    chunks.append(" ".join(s_chunk))
            else:
                curr_paras.append(p)
                curr_words = p_len

    if curr_paras:
        chunks.append("\n\n".join(curr_paras))

    return chunks


# Matches live article headings even with:
# - leading Wingdings/PUA glyphs or asterisk markers (e.g., Art. 370)
# - footnote markers before the number (e.g., 2[21A.)
# - footnote markers + newline between the number and title (e.g., 368.\n1[Power..., 334. 4[Reservation..., 338. 1[National...)
ARTICLE_HEADING_PATTERN = re.compile(
    r"(?:^|\n)\s*[\uf000-\uf0ff\*†‡\s]*(?:\d+\[|\*+\[)?(\d+[A-Z]?)\.\s*(?:\n\s*)?(?:\d+\[|\*+\[)?([A-Za-z][\s\S]{1,250}?)\s*(?:\]\s*)?[.—]\s*(?:—|\s)*",
    re.MULTILINE,
)


def extract_constitution_articles(pdf_path: Path) -> List[Tuple[str, str, str]]:
    """
    Extracts all live Constitution articles as (article_number, article_title, article_body).
    Fails loudly if the PDF is missing or required articles cannot be parsed.
    """
    if not pdf_path.exists():
        raise FileNotFoundError(f"Constitution PDF not found at {pdf_path}")

    with pymupdf.open(pdf_path) as doc:
        # Page 33 (index 32) starts Part I (Article 1); page 283 (index 282) contains Article 395
        start_page = 32
        end_page = 283

        full_text = ""
        for pno in range(start_page, end_page):
            full_text += clean_constitution_page(doc[pno]) + "\n"

    matches = list(ARTICLE_HEADING_PATTERN.finditer(full_text))
    articles: List[Tuple[str, str, str]] = []

    for i, m in enumerate(matches):
        art_num = m.group(1)
        art_title = re.sub(r"\s+", " ", m.group(2)).strip()
        low = art_title.lower()

        if low.startswith(DISALLOWED_STARTS):
            continue
        if (
            "w.e.f." in low
            or "amendment) act" in low
            or "omitted by" in low
            or "reorganisation act" in low
            or "act, 19" in low
        ):
            continue

        start_pos = m.start()
        end_pos = matches[i + 1].start() if i + 1 < len(matches) else len(full_text)
        art_body = re.sub(r"\n{3,}", "\n\n", full_text[start_pos:end_pos].strip())

        articles.append((art_num, art_title, art_body))

    return articles


def assert_constitution_articles(
    extracted_numbers: Sequence[str],
    indexed_numbers: Optional[Sequence[str]] = None,
    min_articles: int = MIN_CONSTITUTION_ARTICLES,
    canary_articles: Sequence[str] = CANARY_ARTICLES,
) -> None:
    """
    Fails loudly if:
    - Fewer than `min_articles` unique articles were extracted
    - Any article in `canary_articles` is missing
    - Extracted unique article headings do not match indexed unique articles
    """
    extracted_set = set(extracted_numbers)

    missing_canary = [a for a in canary_articles if a not in extracted_set]
    if missing_canary:
        raise AssertionError(
            f"Constitution ingest failed: missing canary article(s): {missing_canary}. "
            f"Extracted {len(extracted_set)} unique articles."
        )

    if len(extracted_set) < min_articles:
        raise AssertionError(
            f"Constitution ingest failed: extracted {len(extracted_set)} unique articles, "
            f"expected at least {min_articles}."
        )

    if indexed_numbers is not None:
        indexed_set = set(indexed_numbers)
        missing_in_index = sorted(extracted_set - indexed_set)
        extra_in_index = sorted(indexed_set - extracted_set)
        if missing_in_index or extra_in_index or len(extracted_set) != len(indexed_set):
            raise AssertionError(
                f"Constitution ingest mismatch: extracted {len(extracted_set)} unique articles, "
                f"indexed {len(indexed_set)}. Missing in index: {missing_in_index}. "
                f"Unexpected in index: {extra_in_index}."
            )


def ingest_constitution(pdf_path: Path) -> Tuple[List[Dict[str, Any]], List[str]]:
    """
    Ingests Constitution of India PDF, extracts all live Articles with regex,
    and returns (chunks, extracted_article_numbers).
    """
    print(f"[*] Reading Constitution from {pdf_path}...")
    articles = extract_constitution_articles(pdf_path)
    extracted_numbers = [art_num for art_num, _, _ in articles]

    assert_constitution_articles(extracted_numbers)

    chunks: List[Dict[str, Any]] = []
    split_count = 0

    for art_num, art_title, art_body in articles:
        sub_chunks = split_text_into_subchunks(art_body, max_words=500)
        if len(sub_chunks) > 1:
            split_count += 1
            for sub_idx, sub_text in enumerate(sub_chunks, 1):
                chunk_id = f"constitution_art_{art_num}_sub_{sub_idx}"
                chunks.append(
                    {
                        "id": chunk_id,
                        "text": sub_text,
                        "metadata": {
                            "type": "constitution",
                            "article_number": str(art_num),
                            "article_title": art_title,
                        },
                    }
                )
        else:
            chunk_id = f"constitution_art_{art_num}"
            chunks.append(
                {
                    "id": chunk_id,
                    "text": sub_chunks[0],
                    "metadata": {
                        "type": "constitution",
                        "article_number": str(art_num),
                        "article_title": art_title,
                    },
                }
            )

    print(
        f"[+] Ingested Constitution: {len(articles)} Articles parsed, "
        f"{split_count} articles split into sub-chunks, {len(chunks)} total chunks."
    )
    return chunks, extracted_numbers


def clean_judgment_page(page: pymupdf.Page) -> str:
    """
    Cleans a judgment PDF page by removing headers, footers, and page numbers.
    """
    blocks = page.get_text("blocks")
    blocks = sorted(blocks, key=lambda b: (b[1], b[0]))
    h = page.rect.height
    clean_blocks = []

    for b in blocks:
        t = b[4].strip()
        y0, y1 = b[1], b[3]
        if not t:
            continue

        # 1. Page numbers near top or bottom edges
        if (y0 < 65 or y1 > h - 65) and re.match(
            r"^(?:page\s+)?\d+(?:\s+of\s+\d+)?$", t, re.IGNORECASE
        ):
            continue

        # 2. Header patterns (y0 < 65)
        if y0 < 65:
            if re.match(r"^https?://judis\.nic\.in", t, re.IGNORECASE):
                continue
            if re.search(r"supreme court (?:of india|reports)", t, re.IGNORECASE):
                continue
            if re.match(r"^shreya singhal vs", t, re.IGNORECASE):
                continue
            if re.match(r"^kesavananda\b", t, re.IGNORECASE):
                continue
            if re.match(r"^part\s+[a-z0-9]+$", t, re.IGNORECASE):
                continue
            if re.match(r"^\d+\s*$", t):
                continue

        # 3. Footer patterns (y1 > h - 65)
        if y1 > h - 65:
            if re.search(r"indian kanoon\s*-", t, re.IGNORECASE):
                continue
            if re.match(r"^(?:page\s+)?\d+(?:\s+of\s+\d+)?$", t, re.IGNORECASE):
                continue
            if re.match(r"^\d+\s*$", t):
                continue

        clean_blocks.append(b[4])

    return "\n".join(clean_blocks)


def derive_case_metadata(file_path: Path) -> Tuple[str, Optional[int]]:
    """
    Derives case name and year from data/manifest.json first,
    then falls back to PDF filename and known landmark metadata.
    """
    manifest_map = load_manifest_judgments()
    if file_path.name.lower() in manifest_map:
        return manifest_map[file_path.name.lower()]

    stem = file_path.stem
    lower_stem = stem.lower()

    year_match = re.search(r"(19\d{2}|20\d{2})", stem)
    year = int(year_match.group(1)) if year_match else None

    clean_name = re.sub(r"[_\-]+", " ", stem)
    clean_name = re.sub(r"\b(19\d{2}|20\d{2})\b", "", clean_name).strip()
    clean_name = " ".join(
        word.capitalize() if not word.isupper() else word for word in clean_name.split()
    )
    if clean_name.startswith("K S "):
        clean_name = "K. S. " + clean_name[4:]

    for key, meta in KNOWN_CASE_METADATA.items():
        if key in lower_stem:
            clean_name = meta[0]
            if year is None:
                year = meta[1]
            break

    return clean_name, year


def ingest_judgment(pdf_path: Path, max_words: int = 500) -> List[Dict[str, Any]]:
    """
    Reads a judgment PDF, removes headers/footers/page numbers,
    and splits into chunks of ~300 to `max_words` words on paragraph boundaries
    (never mid-paragraph). Returns chunks with metadata:
    {type: 'judgment', case_name, year, page}
    """
    case_name, year = derive_case_metadata(pdf_path)
    safe_case_id = re.sub(r"[^a-zA-Z0-9]+", "_", case_name.lower()).strip("_")

    with pymupdf.open(pdf_path) as doc:
        total_pages = len(doc)
        chunks: List[Dict[str, Any]] = []

        curr_paragraphs: List[str] = []
        curr_words = 0
        chunk_start_page = 1
        chunk_index = 1
        min_words = max(280, int(max_words * 0.56))

        for pno in range(total_pages):
            page_num = pno + 1
            page_text = clean_judgment_page(doc[pno])

            # Paragraphs are separated by double newlines or block breaks
            paragraphs = [p.strip() for p in page_text.split("\n\n") if p.strip()]

            for p in paragraphs:
                p_words = len(p.split())
                if not p_words:
                    continue

                if curr_words == 0:
                    chunk_start_page = page_num

                if curr_words + p_words <= max_words:
                    curr_paragraphs.append(p)
                    curr_words += p_words
                else:
                    if curr_words >= min_words:
                        chunk_text = "\n\n".join(curr_paragraphs)
                        chunk_id = f"judg_{safe_case_id}_p{chunk_start_page}_c{chunk_index}"
                        chunks.append(
                            {
                                "id": chunk_id,
                                "text": chunk_text,
                                "metadata": {
                                    "type": "judgment",
                                    "case_name": case_name,
                                    "year": year if year is not None else 0,
                                    "page": chunk_start_page,
                                },
                            }
                        )
                        chunk_index += 1
                        curr_paragraphs = [p]
                        curr_words = p_words
                        chunk_start_page = page_num
                    elif curr_words == 0:
                        chunk_id = f"judg_{safe_case_id}_p{chunk_start_page}_c{chunk_index}"
                        chunks.append(
                            {
                                "id": chunk_id,
                                "text": p,
                                "metadata": {
                                    "type": "judgment",
                                    "case_name": case_name,
                                    "year": year if year is not None else 0,
                                    "page": chunk_start_page,
                                },
                            }
                        )
                        chunk_index += 1
                        curr_paragraphs = []
                        curr_words = 0
                    else:
                        chunk_text = "\n\n".join(curr_paragraphs)
                        chunk_id = f"judg_{safe_case_id}_p{chunk_start_page}_c{chunk_index}"
                        chunks.append(
                            {
                                "id": chunk_id,
                                "text": chunk_text,
                                "metadata": {
                                    "type": "judgment",
                                    "case_name": case_name,
                                    "year": year if year is not None else 0,
                                    "page": chunk_start_page,
                                },
                            }
                        )
                        chunk_index += 1
                        curr_paragraphs = [p]
                        curr_words = p_words
                        chunk_start_page = page_num

        if curr_paragraphs:
            chunk_text = "\n\n".join(curr_paragraphs)
            chunk_id = f"judg_{safe_case_id}_p{chunk_start_page}_c{chunk_index}"
            chunks.append(
                {
                    "id": chunk_id,
                    "text": chunk_text,
                    "metadata": {
                        "type": "judgment",
                        "case_name": case_name,
                        "year": year if year is not None else 0,
                        "page": chunk_start_page,
                    },
                }
            )

    print(
        f"[+] Ingested Judgment: {case_name} ({year}) -> "
        f"{len(chunks)} chunks across {total_pages} pages."
    )
    return chunks


def find_judgment_pdfs() -> List[Path]:
    """Finds all judgment PDFs from data/judgments/ or data/judgements/."""
    paths = []
    for d in [DATA_DIR / "judgments", DATA_DIR / "judgements"]:
        if d.exists() and d.is_dir():
            paths.extend(d.glob("*.pdf"))

    return sorted(list({p.resolve() for p in paths}))


def store_in_chromadb(
    chunks: List[Dict[str, Any]],
    db_path: Path,
    collection_name: str = COLLECTION_NAME,
    rebuild: bool = False,
) -> chromadb.Collection:
    """
    Stores chunks in persistent ChromaDB collection using default embedding function.
    Guarantees idempotency via upsert with deterministic IDs.
    """
    print(f"\n[*] Connecting to ChromaDB persistent storage at {db_path}...")
    db_path.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(db_path))

    if rebuild:
        existing_names = {getattr(c, "name", c) for c in client.list_collections()}
        if collection_name in existing_names:
            client.delete_collection(name=collection_name)
            print(f"[*] Rebuilding collection '{collection_name}' from scratch...")

    collection = client.get_or_create_collection(name=collection_name)

    print(f"[*] Storing {len(chunks)} chunks in collection '{collection_name}' (batch size: 100)...")

    batch_size = 100
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i : i + batch_size]
        ids = [c["id"] for c in batch]
        documents = [c["text"] for c in batch]
        metadatas = [c["metadata"] for c in batch]

        collection.upsert(ids=ids, documents=documents, metadatas=metadatas)

    print(f"[✓] Upsert complete. Total items in '{collection_name}': {collection.count()}")
    return collection


def verify_indexed_constitution(
    collection: chromadb.Collection, extracted_numbers: List[str]
) -> None:
    """Asserts that every extracted article heading is present in ChromaDB."""
    stored = collection.get(where={"type": "constitution"}, include=["metadatas"])
    indexed_numbers = [
        str(m.get("article_number", "")) for m in (stored.get("metadatas") or [])
    ]
    assert_constitution_articles(extracted_numbers, indexed_numbers=indexed_numbers)
    print(
        f"[✓] Constitution verified in ChromaDB: {len(set(indexed_numbers))} unique articles "
        f"(extracted={len(set(extracted_numbers))}, all canary articles present)."
    )


def print_summary_and_samples(chunks: List[Dict[str, Any]], collection: chromadb.Collection) -> None:
    """Prints chunk counts, Constitution ratio, and 5 random samples."""
    const_chunks = [c for c in chunks if c["metadata"].get("type") == "constitution"]
    judg_chunks = [c for c in chunks if c["metadata"].get("type") == "judgment"]
    const_ratio = len(const_chunks) / len(chunks) if chunks else 0.0

    cases_breakdown: Dict[str, int] = {}
    for c in judg_chunks:
        c_name = c["metadata"].get("case_name", "Unknown")
        cases_breakdown[c_name] = cases_breakdown.get(c_name, 0) + 1

    print("\n" + "=" * 70)
    print("                    INGESTION SUMMARY")
    print("=" * 70)
    print(f"Total Chunks Prepared:      {len(chunks)}")
    print(f"ChromaDB Collection Count:  {collection.count()}")
    print(f"  • Constitution Chunks:    {len(const_chunks)} ({const_ratio * 100:.1f}%)")
    print(f"  • Judgment Chunks:        {len(judg_chunks)} ({(1 - const_ratio) * 100:.1f}%)")
    print("\nJudgment Breakdown by Case:")
    for case, count in sorted(cases_breakdown.items()):
        print(f"  - {case}: {count} chunks")

    print("\n" + "=" * 70)
    print("                    5 RANDOM SAMPLE CHUNKS")
    print("=" * 70)

    sample_size = min(5, len(chunks))
    random_samples = random.sample(chunks, sample_size)

    for idx, sample in enumerate(random_samples, 1):
        meta = sample["metadata"]
        words = len(sample["text"].split())
        preview = " ".join(sample["text"].split())[:220]

        print(f"\n[Sample {idx}/{sample_size}] ID: {sample['id']}")
        print(f"  Type:        {meta.get('type')}")
        if meta.get("type") == "constitution":
            print(f"  Article:     {meta.get('article_number')} - {meta.get('article_title')}")
        else:
            print(f"  Case:        {meta.get('case_name')}")
            print(f"  Year:        {meta.get('year')}")
            print(f"  Page:        {meta.get('page')}")
        print(f"  Word Count:  {words} words")
        print(f"  Preview:     \"{preview}...\"")

    print("\n" + "=" * 70)
    print("                    INGESTION COMPLETE")
    print("=" * 70)


def main():
    print("======================================================================")
    print("              LEXINDIA LEGAL DATA INGESTION PIPELINE")
    print("======================================================================\n")

    all_chunks: List[Dict[str, Any]] = []

    # 1. Ingest Constitution (fails loudly if < MIN_CONSTITUTION_ARTICLES or canary missing)
    const_chunks, extracted_articles = ingest_constitution(CONSTITUTION_PDF)
    all_chunks.extend(const_chunks)

    # 2. Ingest Judgments
    judgment_files = find_judgment_pdfs()
    print(f"\n[*] Found {len(judgment_files)} judgment PDF(s) to process.")
    for pdf in judgment_files:
        judg_chunks = ingest_judgment(pdf)
        all_chunks.extend(judg_chunks)

    if not all_chunks:
        raise RuntimeError("No chunks extracted. Please verify data/ directory contents.")

    # 3. Store in persistent ChromaDB collection (full rebuild keeps index clean)
    collection = store_in_chromadb(all_chunks, CHROMA_DB_DIR, COLLECTION_NAME, rebuild=True)

    # 4. Assert extracted == indexed Constitution articles
    verify_indexed_constitution(collection, extracted_articles)

    # 5. Print summary and samples
    print_summary_and_samples(all_chunks, collection)


if __name__ == "__main__":
    main()
