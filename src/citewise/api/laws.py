"""The full laws.

GET /laws               a page with all laws and a search box
GET /laws/{celex}.pdf   our own copy of one law, so a link works when EUR-Lex is down
"""

import json
from collections import defaultdict
from functools import cache
from html import escape
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, HTMLResponse

LAWS_FOLDER = Path("data/raw/eu_banking")

# The groups in the manifest -> the headings on the page, in this order.
GROUPS = {
    "payments": "Payments",
    "consumer": "Consumers",
    "aml": "Money laundering",
    "digital": "Digital and data",
    "markets": "Financial markets",
    "prudential": "Bank capital and accounts",
    "supervision": "Supervision",
    "resolution": "Failing banks and deposits",
    "reporting": "Reporting",
    "sustainability": "Sustainability",
}

LIST_PAGE = Path(__file__).with_name("laws.html")  # the page around the list

router = APIRouter()


@cache
def all_laws() -> list[dict]:
    """The manifest: one entry for every law."""
    manifest = LAWS_FOLDER / "manifest.json"
    if not manifest.is_file():
        return []
    return json.loads(manifest.read_text(encoding="utf-8"))


@cache
def pdf_paths() -> dict[str, Path]:
    """Every law's number and its PDF, e.g. "32014L0092" -> .../PAD.pdf."""
    return {law["celex"]: LAWS_FOLDER / law["path"] for law in all_laws()}


@cache
def list_page() -> str:
    laws_by_group = defaultdict(list)
    for law in all_laws():
        laws_by_group[GROUPS.get(law["category"], "Other")].append(law)

    parts = []
    for group in [*GROUPS.values(), "Other"]:
        laws = sorted(laws_by_group[group], key=lambda law: law["title"])
        if not laws:
            continue
        # escape() = a "<" in a title can't become part of our page
        rows = "".join(
            f'<li><a href="/laws/{escape(law["celex"])}.pdf">'
            f"<b>{escape(law['short_name'])}</b> {escape(law['title'])}"
            f"<small>{escape(law['document_date'][:4])} · {escape(law['celex'])}</small></a></li>"
            for law in laws
        )
        parts.append(f"<section><h2>{escape(group)}</h2><ul>{rows}</ul></section>")
    return LIST_PAGE.read_text(encoding="utf-8").replace("<!-- LAWS -->", "".join(parts))


@router.get("/laws", response_class=HTMLResponse)
def get_all_laws() -> str:
    return list_page()


@router.get("/laws/{celex}.pdf")
def get_law(celex: str) -> FileResponse:
    # We only look the number up in our own list. It never becomes part of a path,
    # so nobody can use it to open other files on the server.
    path = pdf_paths().get(celex)
    if path is None or not path.is_file():
        raise HTTPException(404, "We don't have a PDF of this law.")
    # "inline" = show it in the browser instead of downloading it
    return FileResponse(
        path, media_type="application/pdf", filename=path.name, content_disposition_type="inline"
    )
