import sys
from pathlib import Path

_APP_DIR = Path(__file__).resolve().parent
_ROOT_DIR = _APP_DIR.parent

if str(_APP_DIR) not in sys.path:
    sys.path.insert(0, str(_APP_DIR))

from section_parser import extract_sections_from_html, read_html_file

DATA_PATH = _ROOT_DIR / "data" / "raw" / "apple"

EXPECTED_SECTIONS = {
    "risk_factors",
    "management_discussion",
    "revenue",
    "financial_statements",
}

for file in sorted(DATA_PATH.glob("*_10k.html")):
    html = read_html_file(str(file))
    sections = extract_sections_from_html(html)
    names = {s["section"] for s in sections}

    print(f"\n{file.name}:")
    for sec in sections:
        print(f"  {sec['section']}: {len(sec['text']):,} chars")

    missing = EXPECTED_SECTIONS - names
    if missing:
        print(f"  WARNING missing: {missing}")
