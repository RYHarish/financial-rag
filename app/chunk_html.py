from langchain_text_splitters import RecursiveCharacterTextSplitter

import os
import sys
from pathlib import Path

_APP_DIR = Path(__file__).resolve().parent
_ROOT_DIR = _APP_DIR.parent

if str(_APP_DIR) not in sys.path:
    sys.path.insert(0, str(_APP_DIR))

from chunk_metadata import build_chunk_metadata
from section_parser import (
    extract_sections_from_html,
    html_to_text,
    read_html_file,
)

DATA_PATH = _ROOT_DIR / "data" / "raw" / "apple"
PROCESSED_DIR = _ROOT_DIR / "data" / "processed"

splitter = RecursiveCharacterTextSplitter(
    chunk_size=700,
    chunk_overlap=150,
    separators=["\n\n", "\n", ". ", " ", ""],
)

chunks = []
global_chunk_id = 0

os.makedirs(PROCESSED_DIR, exist_ok=True)

for file in sorted(os.listdir(DATA_PATH)):

    if not file.endswith(".html"):
        continue

    filepath = DATA_PATH / file
    html = read_html_file(filepath)
    year = file.split("_")[0]

    text = html_to_text(html)

    cleaned_output_path = PROCESSED_DIR / f"{year}_cleaned.txt"

    with open(cleaned_output_path, "w", encoding="utf-8") as out:
        out.write(text)

    sections = extract_sections_from_html(html)

    if not sections:
        print(f"WARNING: no sections extracted from {file}")
        continue

    for sec in sections:

        section_name = sec["section"]
        section_text = sec["text"]

        if section_name == "revenue" and len(section_text) <= 4500:
            split_texts = [section_text]
        else:
            split_texts = splitter.split_text(section_text)

        print(
            f"{file} | {section_name} | {len(section_text):,} chars | "
            f"{len(split_texts)} chunks"
        )

        for idx, chunk_text in enumerate(split_texts):

            metadata = build_chunk_metadata(
                company="Apple",
                year=year,
                source=file,
                section=section_name,
                chunk_id=idx,
                paragraph_index=idx,
                global_chunk_id=global_chunk_id,
            )

            chunks.append({
                "text": chunk_text,
                "metadata": metadata,
            })

            global_chunk_id += 1

print(f"\nTotal chunks created: {len(chunks)}")

if chunks:
    print("\nSample metadata:", chunks[0]["metadata"])
    print("\nFirst chunk preview:\n")
    print(chunks[0]["text"][:500])
