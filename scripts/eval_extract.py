"""Check extract.py on the real PDFs, one test case per fix.

Run from the project root:  uv run python scripts/eval_extract.py
Read-only: it writes no files and never touches the database.
Every case comes from a real page we looked at. Run it after every
extraction fix; earlier cases run too, so a new fix can't break an old one.
"""

import re
import tempfile
from collections import Counter
from pathlib import Path

import pymupdf

from citewise.ingestion.extract import PageText, extract_pdf, find_pdfs, is_label_line

FOOTNOTE_REF = re.compile(r"\[\^(\d+)\]")

# Orphan footnote references ([^n] with no footnote n on the page), counted
# with the code BEFORE fix X2 (Dec 18, 2026). After X2 they should not go up.
ORPHAN_BASELINE = {
    "TAXONOMY": 116,
    "NIS2": 82,
    "CRR": 57,
    "CSRD": 50,
    "MIFID2": 42,
    "PSD2": 40,
    "MiCA": 38,
    "DORA": 34,
    "AMLD4": 32,
    "AUDIT-REG": 30,
    "BMR": 30,
    "SECR": 30,
}
# Lines in the body that match is_label_line, over all 74 PDFs, after E1 + X2
# (Dec 18, 2026). What they are: NIS2 landscape annex pages 28 (known gap),
# BAD 1986 odd headers 8, page-1 title boxes of new-format laws (dates and
# "2024/1623"), and a few real text lines such as "575/2013" (CRD4 p.6).
LABELS_LEFT_BASELINE = 71

results: list[tuple[str, str, str]] = []  # (fix, PASS/FAIL/TODO, what was checked)


def check(fix: str, ok: bool, what: str) -> None:
    results.append((fix, "PASS" if ok else "FAIL", what))


def body_lines(page: PageText) -> list[str]:
    return [line.strip() for line in page.page_content.splitlines()]


def orphans(page: PageText) -> int:
    """How many [^n] in the body have no footnote n on the same page."""
    have = {m.group(1) for note in page.footnotes if (m := FOOTNOTE_REF.match(note))}
    return sum(1 for n in FOOTNOTE_REF.findall(page.page_content) if n not in have)


def main() -> None:
    # --- X1: every PDF in the manifest is found ---------------------------
    pdfs = find_pdfs()
    with_images = sum(1 for _, path in pdfs if "with_images" in path.parts)
    check(
        "X1",
        len(pdfs) == 74 and with_images == 25,
        f"find_pdfs: {len(pdfs)} PDFs, {with_images} from with_images/ (want 74, 25)",
    )

    # Extract every PDF once (this is the slow part: a few minutes).
    pages_by_law: dict[str, list[PageText]] = {}
    raw_has_adopted: dict[str, bool] = {}
    for doc, path in pdfs:
        print(f"extracting {doc.short_name} ...", flush=True)
        pages_by_law[doc.short_name] = extract_pdf(doc, path)
        with pymupdf.open(path) as pdf:
            raw_has_adopted[doc.short_name] = any("ADOPTED THIS" in p.get_text() for p in pdf)

    # --- E1: page labels are gone, real text is kept ----------------------
    ai_61 = body_lines(pages_by_law["AI-ACT"][60])  # page 61 (list counts from 0)
    check(
        "E1",
        not any(is_label_line(line) for line in ai_61 if line),
        "AI-ACT p.61: no OJ L / EN / ELI / 61/144 lines in the body",
    )
    sfd_3 = body_lines(pages_by_law["SFD"][2])
    check(
        "E1",
        not any(is_label_line(line) for line in sfd_3 if line),
        "SFD p.3: no EN / Official Journal / 11. 6. 98 / L 166/47 lines in the body",
    )

    lost = [
        law
        for law, pages in pages_by_law.items()
        if raw_has_adopted[law] and not any("ADOPTED THIS" in p.page_content for p in pages)
    ]
    check(
        "E1",
        not lost,
        f"'... ADOPTED THIS ...' line kept in every law that has it (lost in: {lost})",
    )

    left = sum(
        1
        for pages in pages_by_law.values()
        for p in pages
        for line in body_lines(p)
        if line and is_label_line(line)
    )
    check(
        "E1",
        left <= LABELS_LEFT_BASELINE,
        f"label-like lines left in the body, all PDFs: {left} (baseline {LABELS_LEFT_BASELINE})",
    )

    # --- X2: footnotes split into two blocks stay together ----------------
    tax_2 = pages_by_law["TAXONOMY"][1]
    in_notes = any("Action Programme to 2020" in note for note in tax_2.footnotes)
    in_body = "Action Programme to 2020" in tax_2.page_content
    check(
        "X2",
        in_notes and not in_body,
        f"TAXONOMY p.2: 'Action Programme to 2020' in footnotes={in_notes}, in body={in_body}",
    )

    orphan_now = Counter(
        {law: sum(orphans(p) for p in pages) for law, pages in pages_by_law.items()}
    )
    for law, before in ORPHAN_BASELINE.items():
        check(
            "X2",
            orphan_now[law] <= before,
            f"{law}: orphan [^n] refs {orphan_now[law]} (before X2: {before})",
        )
    print(
        f"\norphan [^n] refs, all PDFs: {sum(orphan_now.values())}; "
        f"top now: {orphan_now.most_common(8)}"
    )

    # --- E1 (band widened to 11%): new-format page 1 title box is a label --
    ai_1 = pages_by_law["AI-ACT"][0].page_content
    check(
        "E1",
        "2024/1689\n12.7.2024" not in ai_1 and ai_1.startswith("REGULATION (EU) 2024/1689"),
        "AI-ACT p.1: title box (L series / 2024/1689 / 12.7.2024) removed, title kept",
    )

    # --- X3: one body size per document finds these footnotes -------------
    # (with a per-page size they were 0 footnotes on these pages)
    for law, page_no, want in [("PSD2", 1, 8), ("TAXONOMY", 6, 22), ("DORA-DIR", 2, 10)]:
        got = len(pages_by_law[law][page_no - 1].footnotes)
        check("X3", got >= want, f"{law} p.{page_no}: {got} footnotes (want >= {want})")

    # --- X2/X3 guard: small-print ANNEX text must stay in the body ---------
    # Numbered annex points "(1) ..." are not footnotes when the body never
    # points to them with [^1]. Found by pdf-auditor on Dec 18, 2026.
    for law, page_no, starts in [
        ("SEPA", 14, "(1) In addition to the essential requirements"),
        ("MCD", 46, "(1) Name, telephone number"),
        ("MCD", 49, "(7) Where the currency"),
    ]:
        page = pages_by_law[law][page_no - 1]
        check(
            "X3",
            starts in page.page_content and not page.footnotes,
            f"{law} p.{page_no}: annex text in body, 0 footnotes (got {len(page.footnotes)})",
        )

    # --- X4: tables come out as rows, once -------------------------------
    crr_76 = pages_by_law["CRR"][75]
    row = "| Risk weight | 0 % | 20 % | 50 % | 100 % | 100 % | 150 % |"
    check(
        "X4",
        crr_76.page_content.count(row) == 1 and "Risk weight\n0 %" not in crr_76.page_content,
        "CRR p.76: risk-weight row once as '| Risk weight | 0 % | 20 % | ...', no scrambled copy",
    )
    check(
        "X4",
        bool(crr_76.tables) and crr_76.tables[0].startswith("|Credit quality step|"),
        "CRR p.76: tables[0] is the markdown table starting '|Credit quality step|'",
    )
    table_count = sum(len(p.tables) for pages in pages_by_law.values() for p in pages)
    print(f"tables found, all PDFs: {table_count} (pdf-auditor counted 256 on Dec 18)")
    check("X4", table_count >= 250, f"tables found, all PDFs: {table_count} (want about 256)")

    # --- X6: every page knows its law; a broken PDF is not hidden ---------
    by_celex = {doc.short_name: doc.celex for doc, _ in pdfs}
    wrong = [
        law for law, pages in pages_by_law.items() if any(p.celex != by_celex[law] for p in pages)
    ]
    check("X6", not wrong, f"every page has its law's celex (wrong in: {wrong})")

    with tempfile.TemporaryDirectory() as folder:
        broken = Path(folder) / "broken.pdf"
        broken.write_bytes(b"this is not a PDF")
        try:
            extract_pdf(pdfs[0][0], broken)
            raised = False
        except Exception:  # noqa: BLE001 - any error is what we want here
            raised = True
    check("X6", raised, "a broken PDF raises an error instead of returning []")

    # --- Parked (footnotes): listed so nobody forgets them ----------------
    results.append(
        (
            "X5",
            "TODO",
            "parked: CRR p.141 [^0], p.162 1/C[^1], CRR3 p.69 ][^2], MCD p.38 t[^1] -> digits",
        )
    )

    print()
    for fix, status, what in results:
        print(f"{status:4}  {fix:3}  {what}")
    failed = sum(1 for _, status, _ in results if status == "FAIL")
    print(f"\n{failed} failed, {sum(1 for r in results if r[1] == 'PASS')} passed")


if __name__ == "__main__":
    main()
