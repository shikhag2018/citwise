import json
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

import pymupdf

MANIFEST = Path("data/raw/eu_banking/manifest.json")
OUTPUT_DIR = Path("data/processed/eu_banking/without_images")

# --- Footnotes -------------------------------------------------------------
# EU laws print footnotes at the bottom of a page in a smaller font, numbered
# (1), (2), ... exactly like recitals. In the text, the reference to a footnote
# is a small raised number: "... of the Council (4), the ...".
# We write every footnote number as "[^4]", so it can never be mistaken for a
# recital "(4)", and we keep the footnotes apart from the page text.

SUPERSCRIPT_FLAG = 1  # PyMuPDF sets bit 0 of span["flags"] for raised text
RAISED_BY = 1.0  # a span whose baseline is this many points above the line's is raised
FOOTNOTE_SIZE_RATIO = 0.9  # footnote blocks use a font smaller than 90% of the body font

MARKER_ONLY = re.compile(r"\(?\s*(\d+)\s*\)?")  # a span that is just a number: "4" or "(4)"
BRACKETED_MARKER = re.compile(r"\(\s*(\[\^\d+\])\s*\)")  # "([^4])" -> "[^4]"
FOOTNOTE_START = re.compile(r"\[\^\d+\]|\(\d+\)")  # a footnote line starts with its number
PLAIN_FOOTNOTE_NUMBER = re.compile(r"^\((\d+)\)")  # "(4)" at the start of a footnote
FOOTNOTE_NUMBER = re.compile(r"\[\^(\d+)\]|\((\d+)\)")  # the number a footnote starts with
BODY_REF = re.compile(r"\[\^(\d+)\]")  # a footnote reference inside the body text


# --- Page labels -------------------------------------------------------------
# Every page has small labels at its top or bottom edge, for example
#   old laws:  "EN" / "Official Journal of the European Union" / "11. 6. 98" / "L 166/47"
#   new laws:  "OJ L, 12.7.2024" / "EN" / "ELI: http://data.europa.eu/eli/..." / "61/144"
# A PDF stores text in the order it was drawn, not top to bottom, so these
# labels often come LAST in the text. That is why we find them by WHERE they
# are on the page (a band at the top or bottom), not by their order.
# A block is only dropped if it is in a band AND every line looks like a label,
# so a real sentence near the edge ("HAVE ADOPTED THIS DIRECTIVE:") is kept.

TOP_BAND = 0.11  # the top 11% of the page (the page-1 title box of new laws ends at ~10.1%)
BOTTOM_BAND = 0.94  # everything below 94% of the page height

# Each pattern must match a WHOLE line (after extra spaces are squeezed out).
LABEL_LINE_PATTERNS = [
    re.compile(r"EN"),
    re.compile(r"(Official Journal)?( ?of the European (Union|Communities))?"),
    re.compile(r"OJ [LC], \d{1,2}\.\d{1,2}\.\d{4}"),  # OJ L, 12.7.2024
    re.compile(r"[LC] series"),  # L series
    re.compile(r"(No )?[LC] ?\d+ ?/ ?\d+"),  # L 166/47, No L 345/ 1, No L 372 / 6
    re.compile(r"\d+/\d+"),  # 61/144 (page of pages) or 2024/1689 (law number)
    re.compile(r"\d{1,2} ?\. ?\d{1,2} ?\. ?\d{2,4}"),  # 12.7.2024, 11. 6. 98
    re.compile(r"ELI: http\S+"),  # ELI: http://data.europa.eu/eli/reg/2024/1689/oj
]


def is_label_line(text: str) -> bool:
    """True if this one line looks like a page label."""
    text = " ".join(text.split())  # squeeze odd spaces (e.g. "L\u2002 166/47")
    return any(pattern.fullmatch(text) for pattern in LABEL_LINE_PATTERNS)


def is_page_label(block: dict, page_height: float) -> bool:
    """True if this text block is a page label: at the edge AND made only of labels."""
    top, bottom = block["bbox"][1], block["bbox"][3]
    at_edge = bottom < page_height * TOP_BAND or top > page_height * BOTTOM_BAND
    if not at_edge:
        return False
    lines = ["".join(span["text"] for span in line["spans"]) for line in block["lines"]]
    return all(is_label_line(line) for line in lines)


@dataclass(slots=True, frozen=True)
class Document:
    filename: str
    path: str
    title: str
    official_title: str
    short_name: str
    celex: str
    document_date: str
    category: str
    language: str
    source_url: str


@dataclass(slots=True)
class PageText:
    celex: str  # which law this page belongs to, e.g. "32013R0575"
    page_number: int  # counts from 1, like a PDF viewer
    page_content: str  # body text; tables are in it as "| a | b |" rows
    source: str
    # The page's footnotes, each starting with its number: "[^4] Regulation (EU) No ..."
    footnotes: list[str] = field(default_factory=list)
    # Each table on the page as markdown, kept apart too (for chunking later).
    tables: list[str] = field(default_factory=list)


def main_font_size(spans: list[dict]) -> float:
    """The font size used for most of the characters in these spans."""
    sizes: Counter[float] = Counter()
    for span in spans:
        sizes[round(span["size"], 1)] += len(span["text"].strip())
    return sizes.most_common(1)[0][0] if sizes else 0.0


def line_text(line: dict) -> str:
    """The text of one line, with raised footnote numbers written as "[^4]"."""
    baseline = max(span["origin"][1] for span in line["spans"])
    parts = []
    for span in line["spans"]:
        text = span["text"]
        raised = span["flags"] & SUPERSCRIPT_FLAG or span["origin"][1] < baseline - RAISED_BY
        marker = MARKER_ONLY.fullmatch(text.strip())
        if raised and marker:
            text = f"[^{marker.group(1)}]"
        parts.append(text)
    # The brackets around the number are sometimes normal-size text: "(" + "4" + ")".
    return BRACKETED_MARKER.sub(r"\1", "".join(parts))


def split_footnotes(lines: list[str]) -> list[str]:
    """Split the lines of a footnote block into one item per footnote.

    A line starting with a number starts a new footnote; any other line
    continues the footnote before it. Every item starts with "[^n]".
    """
    notes: list[str] = []
    for line in lines:
        if FOOTNOTE_START.match(line) or not notes:
            notes.append(PLAIN_FOOTNOTE_NUMBER.sub(r"[^\1]", line))
        else:
            notes[-1] += "\n" + line
    return notes


def text_blocks(page: pymupdf.Page) -> list[dict]:
    """The page's text blocks, without images and without page labels."""
    return [
        b
        for b in page.get_text("dict")["blocks"]
        if b["type"] == 0  # 0 = text (1 would be an image)
        and not is_page_label(b, page.rect.height)
    ]


def document_body_size(pdf: pymupdf.Document) -> float:
    """The font size of normal text, worked out once for the WHOLE document.

    Per page this can go wrong: on a page that is mostly footnotes, the small
    footnote size is the most common one, so nothing looks small there.
    """
    spans = [
        span
        for page in pdf.pages()
        for block in text_blocks(page)
        for line in block["lines"]
        for span in line["spans"]
    ]
    return main_font_size(spans)


# --- Tables ------------------------------------------------------------------
# Plain text reads a table cell by cell: "Credit quality step 1 2 3 Risk weight
# 0 % 20 % ...", and which number belongs to which column is lost.
# find_tables() reads the grid properly. We write each row as one line,
# "| Risk weight | 0 % | 20 % | ... |", and drop the plain-text copy.

MIN_TABLE_ROWS = 2
MIN_TABLE_COLS = 2  # a 1-column "table" is usually just a box drawn around text


def find_page_tables(page: pymupdf.Page) -> list:
    """The real tables on the page (at least 2 rows and 2 columns)."""
    return [
        table
        for table in page.find_tables().tables
        if table.row_count >= MIN_TABLE_ROWS and table.col_count >= MIN_TABLE_COLS
    ]


def table_lines(table) -> list[str]:
    """One "| a | b | c |" line per table row."""
    rows = table.extract()  # a list of rows; each row is a list of cell texts
    if table.header.external:  # the header row sits just above the table's box
        rows = [table.header.names, *rows]
    lines = []
    for row in rows:
        # A cell can hold several lines, or be empty (None): make it one short text.
        cells = [" ".join((cell or "").split()) for cell in row]
        if any(cells):
            lines.append("| " + " | ".join(cells) + " |")
    return lines


def table_index(block: dict, tables: list) -> int | None:
    """Which table this text block sits inside (by its centre point), or None."""
    x0, y0, x1, y1 = block["bbox"]
    centre = pymupdf.Point((x0 + x1) / 2, (y0 + y1) / 2)
    for number, table in enumerate(tables):
        if pymupdf.Rect(table.bbox).contains(centre):
            return number
    return None


def read_page(
    page: pymupdf.Page, body_size: float | None = None
) -> tuple[str, list[str], list[str]]:
    """Return the page's body text, its footnotes and its tables, kept apart.

    body_size is the normal font size of the document (see document_body_size).
    If it is not given, it is worked out from this page alone.
    """
    blocks = text_blocks(page)
    if body_size is None:
        body_size = main_font_size([s for b in blocks for ln in b["lines"] for s in ln["spans"]])

    tables = find_page_tables(page)
    placed: set[int] = set()  # tables already written into the body

    # First, the lines, top edge and "is it small?" of every block.
    # A block inside a table is replaced by that table's rows (only once).
    infos: list[tuple[float, bool, list[str]]] = []
    for block in blocks:
        number = table_index(block, tables)
        if number is not None:
            if number not in placed:
                placed.add(number)
                infos.append((block["bbox"][1], False, table_lines(tables[number])))
            continue
        lines = [line_text(line) for line in block["lines"] if line["spans"]]
        lines = [line.strip() for line in lines if line.strip()]
        if not lines:
            continue
        block_spans = [s for line in block["lines"] for s in line["spans"]]
        is_small = main_font_size(block_spans) < body_size * FOOTNOTE_SIZE_RATIO
        infos.append((block["bbox"][1], is_small, lines))  # bbox[1] = top edge

    # A small block that starts with "(4)" is only a footnote if the body text
    # on this page really points to it with a raised marker "[^4]". Otherwise
    # it is small-print law text, e.g. the numbered points of an annex
    # (SEPA p.14: "(1) In addition to the essential requirements...").
    referenced = set(
        BODY_REF.findall(" ".join(" ".join(ls) for _, small, ls in infos if not small))
    )

    def is_footnote_start(line: str) -> bool:
        number = FOOTNOTE_NUMBER.match(line)
        if number is None:
            return False
        return (number.group(1) or number.group(2)) in referenced

    # The footnote zone starts at the highest small block that starts a real
    # footnote. Every small block BELOW that line is footnote text, even a
    # block without a number (it continues the footnote above it).
    starts = [top for top, small, lines in infos if small and is_footnote_start(lines[0])]
    zone_top = min(starts) if starts else None

    body_blocks: list[str] = []
    footnote_parts: list[tuple[float, list[str]]] = []
    for top, is_small, lines in infos:  # body keeps the PDF's own order
        if is_small and zone_top is not None and top >= zone_top:
            footnote_parts.append((top, lines))
        else:
            body_blocks.append("\n".join(lines))

    # Footnotes are read from top to bottom, so a block without a number
    # is glued to the footnote printed just above it.
    footnote_parts.sort(key=lambda part: part[0])
    footnotes = split_footnotes([line for _, lines in footnote_parts for line in lines])

    # A table with no text block inside it (rare) goes at the end of the page.
    for number, table in enumerate(tables):
        if number not in placed:
            body_blocks.append("\n".join(table_lines(table)))

    return "\n".join(body_blocks), footnotes, [table.to_markdown() for table in tables]


def extract_pdf(doc_info: Document, pdf_path: Path) -> list[PageText]:
    """Read a PDF page by page and return the text, footnotes and tables of each page.

    There is no try/except here on purpose: if a PDF is broken, the error
    stops the run and names the file, instead of the law silently going missing.
    """
    with pymupdf.open(pdf_path) as pdf:
        body_size = document_body_size(pdf)  # one size for the whole law
        pages = []
        for page in pdf.pages():
            body, footnotes, tables = read_page(page, body_size)
            pages.append(
                PageText(
                    celex=doc_info.celex,
                    page_number=page.number + 1,  # PyMuPDF counts from 0
                    page_content=body,
                    source=str(pdf_path),
                    footnotes=footnotes,
                    tables=tables,
                )
            )
        return pages


def find_pdfs() -> list[tuple[Document, Path]]:
    """Read the manifest and return every PDF in it that exists on disk.

    All PDFs are included, also the ones in with_images/ (tables, formulas):
    the folder a PDF sits in no longer decides whether we read it.
    """
    entries = json.loads(MANIFEST.read_text(encoding="utf-8"))
    base_dir = MANIFEST.parent
    found = []

    for entry in entries:
        doc_info = Document(**entry)
        pdf_path = base_dir / doc_info.path
        if not pdf_path.exists():
            print(f"File not found: {pdf_path}")
            continue
        found.append((doc_info, pdf_path))
    return found


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for doc_info, pdf_path in find_pdfs():
        print(f"Extracting text from {pdf_path}...")
        pages = extract_pdf(doc_info, pdf_path)

        out = OUTPUT_DIR / f"{pdf_path.stem}.jsonl"
        with out.open("w", encoding="utf-8") as f:
            for page in pages:
                f.write(json.dumps(asdict(page), ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
