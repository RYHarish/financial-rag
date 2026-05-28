import os
import sys
from pathlib import Path

_APP_DIR = Path(__file__).resolve().parent
_ROOT_DIR = _APP_DIR.parent

if str(_APP_DIR) not in sys.path:
    sys.path.insert(0, str(_APP_DIR))

from section_parser import extract_sections_from_html, read_html_file

DATA_PATH = _ROOT_DIR / "data" / "raw" / "apple"

documents = []

for file in sorted(os.listdir(DATA_PATH)):

    if not file.endswith(".html"):
        continue

    filepath = DATA_PATH / file
    html = read_html_file(filepath)
    year = file.split("_")[0]

    extracted_sections = extract_sections_from_html(html)

    for sec in extracted_sections:

        documents.append({
            "text": sec["text"],
            "metadata": {
                "company": "Apple",
                "year": year,
                "source": file,
                "section": sec["section"]
            }
        })

print(f"Loaded {len(documents)} section documents")

for doc in documents[:5]:
    print(doc["metadata"])
