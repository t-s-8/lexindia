#!/usr/bin/env python3
"""
backend/ingest.py

Ingests Indian legal corpus into ChromaDB:
1. Constitution of India:
   - Reads data/constitution.pdf using PyMuPDF.
   - Splits into one chunk per Article using regex patterns like
     '21. Protection of life and personal liberty'.
   - Stores metadata: {type: 'constitution', article_number, article_title}.
   - Splits any Article over 500 words into sub-chunks with identical metadata.
2. Landmark Judgments:
   - Reads every PDF in data/judgments/ (or data/judgements/).
   - Strips running headers, footers, and page numbers.
   - Splits into chunks of ~300 to 500 words on paragraph boundaries (never mid-paragraph).
   - Stores metadata: {type: 'judgment', case_name, year, page}.
3. Persistent Vector Store:
   - Stores chunks in persistent ChromaDB at backend/chroma_db.
   - Uses Chroma's default embedding function (all-MiniLM-L6-v2 via ONNX).
   - Safe to re-run without duplicates (deterministic IDs with upsert).
4. Reporting:
   - Prints chunk count breakdown and 5 random samples at the end.
"""

import glob
import os
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import chromadb
import pymupdf
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Base directories
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
CONSTITUTION_PDF = DATA_DIR / "constitution.pdf"
CHROMA_DB_DIR = BASE_DIR / "backend" / "chroma_db"
COLLECTION_NAME = "lex_india"

# Mapping for landmark cases if not specified in filename
KNOWN_CASE_METADATA = {
    "puttaswamy": ("Justice K. S. Puttaswamy v. Union of India", 2017),
    "maneka": ("Maneka Gandhi v. Union of India", 1978),
    "navtej": ("Navtej Singh Johar v. Union of India", 2018),
    "shreya": ("Shreya Singhal v. Union of India", 2015),
    "kesavananda": ("Kesavananda Bharati v. State of Kerala", 1973),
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


def clean_constitution_page(page: pymupdf.Page) -> str:
    """
    Cleans a page of constitution.pdf by removing running headers,
    page numbers, and bottom editorial footnotes.
    """
    blocks = page.get_text("blocks")
    # Sort blocks vertically, then horizontally
    blocks = sorted(blocks, key=lambda b: (b[1], b[0]))
    clean_lines = []
    page_height = page.rect.height

    for b in blocks:
        text = b[4].strip()
        y0, y1 = b[1], b[3]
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

        clean_lines.append(b[4])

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


def ingest_constitution(pdf_path: Path) -> List[Dict[str, Any]]:
    """
    Ingests Constitution of India PDF, extracts all Articles with regex,
    and returns chunks with metadata:
    {type: 'constitution', article_number, article_title}
    """
    if not pdf_path.exists():
        print(f"[!] Constitution PDF not found at {pdf_path}")
        return []

    print(f"[*] Reading Constitution from {pdf_path}...")
    doc = pymupdf.open(pdf_path)

    # In constitution.pdf:
    # Page 33 (index 32) starts Part I (Article 1)
    # Page 283 (index 282) contains Article 395 (Repeals)
    # Page 284 starts FIRST SCHEDULE
    start_page = 32
    end_page = 283

    full_text = ""
    for pno in range(start_page, end_page):
        full_text += clean_constitution_page(doc[pno]) + "\n"

    # Regex pattern to match articles:
    # E.g.: '21. Protection of life and personal liberty.—'
    # Or '2[21A. Right to education.—'
    art_pattern = re.compile(
        r"(?:^|\n)\s*(?:\d+\[|\*+\[)?(\d+[A-Z]?)\.\s+([A-Za-z][\s\S]{1,250}?)\s*[.—]\s*(?:—|\s)*",
        re.MULTILINE,
    )

    matches = list(art_pattern.finditer(full_text))
    articles = []

    for i, m in enumerate(matches):
        art_num = m.group(1)
        art_title = re.sub(r"\s+", " ", m.group(2)).strip()
        low = art_title.lower()

        # Skip editorial annotations and footnotes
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
        art_body = full_text[start_pos:end_pos].strip()

        # Clean excess blank lines
        art_body = re.sub(r"\n{3,}", "\n\n", art_body)

        articles.append((art_num, art_title, art_body))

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
    return chunks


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
    Derives case name and year from the PDF filename and known landmark metadata.
    """
    stem = file_path.stem
    lower_stem = stem.lower()

    # Extract year from filename if present
    year_match = re.search(r"(19\d{2}|20\d{2})", stem)
    year = int(year_match.group(1)) if year_match else None

    # Clean name by replacing underscores with spaces and stripping year
    clean_name = re.sub(r"[_\-]+", " ", stem)
    clean_name = re.sub(r"\b(19\d{2}|20\d{2})\b", "", clean_name).strip()
    clean_name = " ".join(
        word.capitalize() if not word.isupper() else word for word in clean_name.split()
    )
    if clean_name.startswith("K S "):
        clean_name = "K. S. " + clean_name[4:]

    # Fallback to known landmark cases if year not in filename
    if year is None:
        for key, meta in KNOWN_CASE_METADATA.items():
            if key in lower_stem:
                year = meta[1]
                break

    return clean_name, year


def ingest_judgment(pdf_path: Path) -> List[Dict[str, Any]]:
    """
    Reads a judgment PDF, removes headers/footers/page numbers,
    and splits into chunks of ~300 to 500 words on paragraph boundaries
    (never mid-paragraph). Returns chunks with metadata:
    {type: 'judgment', case_name, year, page}
    """
    case_name, year = derive_case_metadata(pdf_path)
    safe_case_id = re.sub(r"[^a-zA-Z0-9]+", "_", case_name.lower()).strip("_")

    doc = pymupdf.open(pdf_path)
    chunks: List[Dict[str, Any]] = []

    curr_paragraphs: List[str] = []
    curr_words = 0
    chunk_start_page = 1
    chunk_index = 1

    for pno in range(len(doc)):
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

            # If adding this paragraph stays within target 500 words:
            if curr_words + p_words <= 500:
                curr_paragraphs.append(p)
                curr_words += p_words
            else:
                # Adding p would exceed 500 words.
                # If current chunk has reached reasonable chunk size (>= 280 words), finalize it:
                if curr_words >= 280:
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
                    # Single paragraph > 500 words: keep paragraph intact ("never mid-paragraph"!)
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
                    # Current chunk is small (<280 words) and adding p overflows 500:
                    # Close current chunk on paragraph boundary and start new one with p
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

    # Flush remaining paragraphs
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
        f"{len(chunks)} chunks across {len(doc)} pages."
    )
    return chunks


def find_judgment_pdfs() -> List[Path]:
    """
    Finds all judgment PDFs from data/judgments/ or data/judgements/.
    """
    paths = []
    for d in [DATA_DIR / "judgments", DATA_DIR / "judgements"]:
        if d.exists() and d.is_dir():
            paths.extend(d.glob("*.pdf"))

    # Return unique sorted paths
    unique_paths = sorted(list({p.resolve() for p in paths}))
    return unique_paths


def store_in_chromadb(
    chunks: List[Dict[str, Any]], db_path: Path, collection_name: str = COLLECTION_NAME
) -> chromadb.Collection:
    """
    Stores chunks in persistent ChromaDB collection using default embedding function.
    Guarantees idempotency via upsert with deterministic IDs.
    """
    print(f"\n[*] Connecting to ChromaDB persistent storage at {db_path}...")
    db_path.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(db_path))

    # Chroma's default embedding function is used when none is explicitly passed
    collection = client.get_or_create_collection(name=collection_name)

    print(f"[*] Storing {len(chunks)} chunks in collection '{collection_name}' (batch size: 100)...")

    batch_size = 100
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i : i + batch_size]
        ids = [c["id"] for c in batch]
        documents = [c["text"] for c in batch]
        metadatas = [c["metadata"] for c in batch]

        # collection.upsert ensures safety to re-run without duplicates
        collection.upsert(ids=ids, documents=documents, metadatas=metadatas)

    print(f"[✓] Upsert complete. Total items in '{collection_name}': {collection.count()}")
    return collection


def print_summary_and_samples(chunks: List[Dict[str, Any]], collection: chromadb.Collection) -> None:
    """
    Prints chunk counts and 5 random samples at the end.
    """
    const_chunks = [c for c in chunks if c["metadata"].get("type") == "constitution"]
    judg_chunks = [c for c in chunks if c["metadata"].get("type") == "judgment"]

    # Judgment breakdown
    cases_breakdown: Dict[str, int] = {}
    for c in judg_chunks:
        c_name = c["metadata"].get("case_name", "Unknown")
        cases_breakdown[c_name] = cases_breakdown.get(c_name, 0) + 1

    print("\n" + "=" * 70)
    print("                    INGESTION SUMMARY")
    print("=" * 70)
    print(f"Total Chunks Prepared:      {len(chunks)}")
    print(f"ChromaDB Collection Count:  {collection.count()}")
    print(f"  • Constitution Chunks:    {len(const_chunks)}")
    print(f"  • Judgment Chunks:        {len(judg_chunks)}")
    print("\nJudgment Breakdown by Case:")
    for case, count in cases_breakdown.items():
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

    # 1. Ingest Constitution
    const_chunks = ingest_constitution(CONSTITUTION_PDF)
    all_chunks.extend(const_chunks)

    # 2. Ingest Judgments
    judgment_files = find_judgment_pdfs()
    print(f"\n[*] Found {len(judgment_files)} judgment PDF(s) to process.")
    for pdf in judgment_files:
        judg_chunks = ingest_judgment(pdf)
        all_chunks.extend(judg_chunks)

    if not all_chunks:
        print("[!] No chunks extracted. Please verify data/ directory contents.")
        return

    # 3. Store in persistent ChromaDB collection
    collection = store_in_chromadb(all_chunks, CHROMA_DB_DIR, COLLECTION_NAME)

    # 4. Print chunk counts and 5 random samples
    print_summary_and_samples(all_chunks, collection)


if __name__ == "__main__":
    main()
