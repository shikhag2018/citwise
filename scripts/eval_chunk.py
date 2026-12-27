"""Check chunk.py on the real PDFs, one test case per sprint.

Run from the project root:  uv run python scripts/eval_chunk.py
Read-only: it writes no files and never touches the database.
Every sprint adds its checks here; earlier checks run too, so a new fix
can't break an old one.

To stay fast it skips table detection (the slow step), so table text comes
out as plain lines here. In the real pipeline tables are "| a | b |" rows.
"""

import re
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import pairwise
from pathlib import Path

from citewise.chunking.chunk import (
    MAX_CHARS,
    SOFT_HYPHEN,
    Chunk,
    chunk_document,
    ends_sentence,
    join_lines,
    letters,
    pack,
)
from citewise.embedding.embedder import get_model
from citewise.ingestion import extract
from citewise.ingestion.clean import clean_page

WORKERS = 4  # how many PDFs we read at the same time
MAX_TOKENS = 512  # the search model ignores everything after this
KNOWN_TOO_LONG = 2  # CRD4 Article 2 and CRD5 Article 1, see TODO

results: list[tuple[str, bool, str]] = []  # (point, passed?, what was checked)

# Known gaps we have not fixed yet. Printed every time, so nobody forgets them.
TODO = [
    "BAD (1986 scan): some headings are on two lines ('Article' / '1'), so they are missed, "
    "Article 1 included",
    "CRD4 Article 2 and CRD5 Article 1: a list of foreign bank names is up to 18 tokens too long, "
    "so search misses the last few words of that part",
    "Chapter titles in small letters or with a normal number ('Section 2') stay glued to the "
    "Article before them, or become a tiny chunk with its name",
]


def check(point: str, ok: bool, what: str) -> None:
    results.append((point, ok, what))


def no_tables(page: object) -> list:
    """Used instead of extract.find_page_tables: pretend a page has no tables."""
    return []


def find_wrong_pages(chunks: list[Chunk], lines: list[tuple[int, str]]) -> list[str]:
    """Look up the start and end of every chunk on the pages it claims.

    This does not trust chunk.py's own page numbers: it searches the page's text.
    """
    page_text: dict[int, str] = {}
    for page, line in lines:
        page_text[page] = page_text.get(page, "") + letters(line)

    wrong = []
    for chunk in chunks:
        text = letters(chunk.text)
        # Ten letters can cross a page break, so we add the few next to it.
        first_pages = page_text[chunk.page_start] + page_text.get(chunk.page_start + 1, "")[:9]
        last_pages = page_text.get(chunk.page_end - 1, "")[-9:] + page_text[chunk.page_end]
        if not chunk.heading.endswith(")") or chunk.heading.endswith("(part 1)"):
            # The heading can be the last line of a page, with the text on the next.
            first_pages = page_text[chunk.page_start] + page_text.get(chunk.page_start + 1, "")
        if text[:10] not in first_pages or text[-10:] not in last_pages:
            wrong.append(f"{chunk.heading} pp.{chunk.page_start}-{chunk.page_end}")
    return wrong


def chunk_pdf(item: tuple[extract.Document, Path]) -> tuple[str, list[Chunk], list[str]]:
    """Extract, clean and chunk one PDF. Runs in a separate process.

    Returns the law's name, its chunks, and the chunks with wrong page numbers.
    """
    extract.find_page_tables = no_tables
    doc, path = item
    pages = [
        clean_page(doc.celex, p.page_number, p.page_content, p.footnotes)
        for p in extract.extract_pdf(doc, path)
    ]
    lines = [(page.page_number, line) for page in pages for line in page.lines]
    footnotes = {page.page_number: page.footnotes for page in pages}
    chunks = chunk_document(doc.celex, lines, footnotes)
    return doc.short_name, chunks, find_wrong_pages(chunks, lines)


def count_articles(chunks: list[Chunk]) -> int:
    return sum(1 for chunk in chunks if chunk.heading.startswith("Article "))


def check_point_4(chunks_by_law: dict[str, list[Chunk]]) -> None:
    """Articles are labelled as Articles, not as recitals."""
    # These three laws say "HAS ADOPTED" and had 0 Article chunks before the fix.
    for law in ("SSMR", "SSM-FR", "BAD"):
        count = count_articles(chunks_by_law.get(law, []))
        check("4", count > 0, f"{law}: {count} Article chunks (was 0)")

    for law in ("SSMR", "SSM-FR"):
        chunks = chunks_by_law.get(law, [])
        has_article_1 = any(c.heading.startswith("Article 1 ") for c in chunks)
        check("4", has_article_1, f"{law}: has a chunk called Article 1")

    without = [law for law, chunks in chunks_by_law.items() if count_articles(chunks) == 0]
    check("4", not without, f"every law has Article chunks (missing in: {without})")

    # A small made-up law with an unknown signal sentence tests the safety net.
    lines = ["(1)", "A reason.", "HAVE DECIDED AS FOLLOWS:", "Article 1", "A rule."]
    headings = [c.heading for c in chunk_document("test", [(1, line) for line in lines])]
    check(
        "4",
        headings == ["Recitals (1)-(1)", "Article 1"],
        f"safety net: 'Article 1' ends the recitals by itself (got {headings})",
    )


# The last recital number in the laws that have 100 or more (checked Dec 25, 2026).
LAST_RECITAL = {
    "CRR": 136,
    "CRD4": 107,
    "BRRD": 133,
    "MIFID2": 170,
    "SRMR": 124,
    "PSD2": 113,
    "GDPR": 173,
    "DORA": 106,
    "NIS2": 144,
    "MiCA": 119,
}


def recital_groups(chunks: list[Chunk]) -> list[tuple[int, int]]:
    """The (first, last) numbers of each recital group: "Recitals (4)-(9)" -> (4, 9)."""
    groups: list[tuple[int, int]] = []
    for chunk in chunks:
        match = re.match(r"Recitals \((\d+)\)-\((\d+)\)", chunk.heading)
        if match:
            group = (int(match.group(1)), int(match.group(2)))
            if group not in groups:  # "(part 2)" of a group repeats its numbers
                groups.append(group)
    return groups


def check_point_5(chunks_by_law: dict[str, list[Chunk]]) -> None:
    """Recitals numbered 100 and up get their own label."""
    for law, want in LAST_RECITAL.items():
        groups = recital_groups(chunks_by_law.get(law, []))
        last = groups[-1][1] if groups else 0
        in_order = all(b[0] == a[1] + 1 for a, b in pairwise(groups))
        check(
            "5",
            last == want and in_order,
            f"{law}: last recital {last} (want {want}), no numbers skipped: {in_order}",
        )

    # "(150)" at the start of a line inside a sentence is not a new recital.
    lines = ["(99)", "A reason, see recital", "(150) of that law.", "(100) Next reason."]
    headings = [c.heading for c in chunk_document("test", [(1, line) for line in lines])]
    check("5", headings == ["Recitals (99)-(100)"], f"'(150)' in a sentence ignored ({headings})")


def check_point_8(chunks_by_law: dict[str, list[Chunk]]) -> None:
    """Words split over two lines are whole again."""
    # Real splits: in the PDF these words end a line with an invisible hyphen.
    for law, broken in [
        ("CRD4", "super visory"),
        ("EMIR", "estab lished"),
        ("SSMR", "insti tutions"),
    ]:
        count = sum(chunk.text.count(broken) for chunk in chunks_by_law.get(law, []))
        check("8", count == 0, f"{law}: '{broken}' found {count} times (want 0)")

    left = sum(
        text.count(SOFT_HYPHEN)
        for chunks in chunks_by_law.values()
        for chunk in chunks
        for text in (chunk.text, chunk.section, *chunk.footnotes)
    )
    check("8", left == 0, f"invisible hyphens left in all chunks: {left} (want 0)")

    joined = join_lines(["the super" + SOFT_HYPHEN, "visory body on cross-", "border cases"])
    want = "the supervisory body on cross-border cases"
    check("8", joined == want, f"split word glued, real hyphen kept: '{joined}'")


def check_point_6(chunks_by_law: dict[str, list[Chunk]], titles: dict[str, str]) -> None:
    """Long Articles are cut at natural breaks."""
    every_chunk = [chunk for chunks in chunks_by_law.values() for chunk in chunks]
    parts = [chunk for chunk in every_chunk if re.search(r"\(part \d+\)$", chunk.heading)]
    cut = sum(not ends_sentence(chunk.text) for chunk in parts)
    share = 100 * cut / len(parts)
    check("6", share < 5, f"{cut} of {len(parts)} parts end mid-sentence: {share:.1f}% (want < 5%)")

    longest = max(len(chunk.text) for chunk in every_chunk)
    check("6", longest <= MAX_CHARS, f"longest chunk: {longest} characters (max {MAX_CHARS})")
    heading = max(len(chunk.heading) for chunk in every_chunk)
    check("6", heading <= 500, f"longest heading: {heading} characters (database column: 500)")

    # Article 17 is cut between its paragraphs, and every part has the title.
    article_17 = [c for c in chunks_by_law["GDPR"] if c.heading.startswith("Article 17 ")]
    starts = [chunk.text[:2] for chunk in article_17]
    named = all("Right to erasure" in chunk.heading for chunk in article_17)
    check("6", starts == ["1.", "2."] and named, f"GDPR Article 17: parts start with {starts}")

    parts_text = pack(["a" * 1000, "b" * 400, "c" * 150])
    sizes = [len(text) for text in parts_text]
    check("6", sizes == [1000, 551], f"a tiny leftover joins its neighbour (sizes {sizes})")

    # What the search model really reads: label + heading + text, in tokens.
    # Same text as text_for_embedding in embed_chunks.py. We don't import that,
    # because it would load the database settings.
    tokenizer = get_model().model.tokenizer
    tokenizer.no_truncation()
    texts = [
        f"{law} ({titles[law]}) - {chunk.heading}: {chunk.text}"
        for law, chunks in chunks_by_law.items()
        for chunk in chunks
    ]
    sizes = [sum(tokens.attention_mask) for tokens in tokenizer.encode_batch(texts)]
    too_long = sum(size > MAX_TOKENS for size in sizes)
    check(
        "6",
        too_long <= KNOWN_TOO_LONG,
        f"{too_long} chunks over {MAX_TOKENS} tokens, longest {max(sizes)} (known: 2, see TODO)",
    )


def check_point_7(chunks_by_law: dict[str, list[Chunk]], wrong: dict[str, list[str]]) -> None:
    """Every part has its own page numbers, not those of the whole Article."""
    # Page 43 has the title, paragraph 1 and (a); paragraphs 2 and 3 are on page 44.
    article_17 = [c for c in chunks_by_law["GDPR"] if c.heading.startswith("Article 17 ")]
    pages = [(chunk.page_start, chunk.page_end) for chunk in article_17]
    check("7", pages == [(43, 44), (44, 44)], f"GDPR Article 17: parts on pages {pages}")

    count = sum(len(items) for items in wrong.values())
    examples = [f"{law} {item}" for law, items in wrong.items() for item in items][:3]
    check("7", count == 0, f"{count} chunks whose text is not on their pages {examples}")

    widest = max(c.page_end - c.page_start for chunks in chunks_by_law.values() for c in chunks)
    check("7", widest <= 1, f"a chunk covers at most {widest + 1} pages (was up to 44)")


def main() -> None:
    pdfs = extract.find_pdfs()
    with ProcessPoolExecutor(WORKERS) as pool:
        answers = list(pool.map(chunk_pdf, pdfs))
    chunks_by_law = {law: chunks for law, chunks, _ in answers}
    wrong_pages = {law: wrong for law, _, wrong in answers}
    check("all", len(chunks_by_law) == 74, f"{len(chunks_by_law)} laws chunked (want 74)")

    check_point_4(chunks_by_law)
    check_point_5(chunks_by_law)
    check_point_8(chunks_by_law)
    check_point_6(chunks_by_law, {doc.short_name: doc.title for doc, _ in pdfs})
    check_point_7(chunks_by_law, wrong_pages)

    for point, ok, what in results:
        print(f"{'PASS' if ok else 'FAIL'}  point {point:3}  {what}")
    for gap in TODO:
        print(f"TODO  {gap}")
    failed = sum(1 for _, ok, _ in results if not ok)
    print(f"\n{failed} failed, {len(results) - failed} passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
