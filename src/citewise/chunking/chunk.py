"""Split cleaned pages into chunks, one chunk per Article (or group of recitals).

An EU law always has the same parts, in this order:
  1. Preamble  - the title and "Having regard to ..." lines
  2. Recitals  - numbered reasons: "(1)", "(2)", ...
  3. Articles  - the actual rules, after "HAVE ADOPTED THIS DIRECTIVE:"
                 (laws made by one institution say "HAS ADOPTED")
  4. Signatures - "Done at Brussels ..." (not useful, we skip it)
  5. Annexes   - "ANNEX I", ... (only some laws have them)

We read the lines from top to bottom and remember which part we are in.
Every time we meet a new heading ("Article 5", "(12)", "ANNEX I"),
we close the current chunk and start a new one.
"""

import json
import re
from dataclasses import asdict, dataclass, field
from itertools import pairwise
from pathlib import Path

INPUT_DIR = Path("data/processed/eu_banking/clean")
OUTPUT_DIR = Path("data/processed/eu_banking/chunks")

# A chunk longer than this is split into parts. About 1,500 characters
# is roughly 350 tokens, well under the 512-token limit of bge-small.
MAX_CHARS = 1500

# Numbers and symbols fill the model's limit faster than normal words do, so
# text full of them (tables, lists of Articles) must also stay under this count.
MAX_WORDS = 400
WORD_OR_SYMBOL = re.compile(r"\w+|[^\w\s]")

# A part shorter than this says too little to be found on its own.
MIN_CHARS = 200

# An Article title takes at most this many lines.
MAX_TITLE_LINES = 4

# Recitals are short, so we put several in one chunk. When a group
# reaches this size, the next recital starts a new group.
RECITAL_GROUP_CHARS = 1000

# Patterns that must match a WHOLE line.
ARTICLE_LINE = re.compile(r"Article \d+[a-z]?")  # "Article 5", "Article 4a"
RECITAL_LINE = re.compile(r"\(\d+\)")  # "(12)" alone on its line
RECITAL_WITH_TEXT = re.compile(r"\((\d+)\) \S.*")  # "(100) In order to ..."
SECTION_LINE = re.compile(r"(SECTION|CHAPTER|TITLE) [IVXLC]+")  # "SECTION II"
ANNEX_LINE = re.compile(r"ANNEX( [IVXLC]+)?")  # "ANNEX" or "ANNEX I"

# Natural places to cut a long Article, from big to small.
PARAGRAPH_START = re.compile(r"\d+[a-z]? ?\.( \S.*)?")  # "1." or "1. Member States ..."
FIRST_PARAGRAPH = re.compile(r"1 ?\.( \S.*)?")
# "(a) ...", "(12) ...", "2.1. ...", "- ..." or a table row "| ... |"
POINT_START = re.compile(r"(\([0-9a-z]+\)|\d+(\.\d+)+\.?|[-\u2013\u2014\u2022])( \S.*)?|\| .*")
SENTENCE_BREAK = re.compile(r"(?<=[.:]) (?=[A-Z(\"'])|(?<=;) ")

# How a sentence or a point ends: ".", ";", ":", "; and", or a table row's "|".
# A closing quote, a bracket or a footnote number "[^4]" may follow.
SENTENCE_END = re.compile(r"([.;:!?|]|[;,] (and|or))['\")]*( ?\[\^\d+\])?[.;]?$")

# A line ending in one of these words goes on in the next line, so it is no title.
NOT_LAST_IN_TITLE = ("the", "a", "of", "to", "in", "by", "and", "or", "for", "with", "on", "this")

# The START of the line that ends the recitals. Two institutions "HAVE ADOPTED"
# a law; one alone (the Council or the ECB) "HAS ADOPTED" it.
ADOPTED_START = re.compile(r"HA(VE|S) ADOPTED THIS")

# A footnote number, as extract.py writes it: "[^4]". In the text it is a
# reference; at the start of a footnote it is that footnote's own number.
FOOTNOTE_REF = re.compile(r"\[\^(\d+)\]")

# Words that really contain a hyphen. When a line ends with one of these
# followed by "-", we keep the hyphen (so "cross-" + "border" = "cross-border").
KEEP_HYPHEN_AFTER = ("cross", "non", "self")

# An invisible hyphen. clean.py leaves it only at the end of a line, where it
# always means that a word was split in two.
SOFT_HYPHEN = "\u00ad"


@dataclass
class Chunk:
    """One piece of a law that we will search later."""

    celex: str  # which document it comes from
    chunk_index: int  # 0, 1, 2, ... in reading order
    section: str  # e.g. "SECTION II - NETTING AND TRANSFER ORDERS" (may be empty)
    heading: str  # e.g. "Article 3" or "Recitals (1)-(9)"
    text: str  # the chunk's text as normal sentences
    page_start: int  # page where the chunk starts
    page_end: int  # page where the chunk ends
    # Only the footnotes this chunk's text refers to, e.g. ["[^4] Regulation (EU) No ..."]
    footnotes: list[str] = field(default_factory=list)


def join_lines(lines: list[str]) -> str:
    """Glue PDF lines back into normal sentences.

    PDF lines break wherever the page edge was. So we join them with spaces.
    If a line ends with "-" and the next line starts with a small letter,
    the word was split in two ("participa-" + "tion"), so we glue them
    without the hyphen. An invisible hyphen at the end always means a split
    word ("super" + "visory"), so there we glue without checking anything.
    """
    text = ""
    for line in lines:
        if not text:
            text = line
            continue
        if text.endswith(SOFT_HYPHEN):
            text = text[:-1] + line  # "super" + "visory" = "supervisory"
            continue

        previous_word = text.split(" ")[-1]
        # A word was split if the line ends with "-" and the next line goes on
        # in small letters ("participa-" + "tion"), or both are in CAPITALS
        # ("PRO-" + "CEEDINGS" in a heading).
        both_capitals = text[-2:-1].isupper() and line[:1].isupper()
        word_was_split = text.endswith("-") and (line[:1].islower() or both_capitals)

        if word_was_split and previous_word.rstrip("-").lower() in KEEP_HYPHEN_AFTER:
            text = text + line  # keep the hyphen: "cross-border"
        elif word_was_split:
            text = text[:-1] + line  # remove the hyphen: "participation"
        else:
            text = text + " " + line
    return text.removesuffix(SOFT_HYPHEN)  # nothing follows the last line


def ends_sentence(line: str) -> bool:
    """True if a line ends where we may cut: "...claims.", "...applies:", "...; or"."""
    return SENTENCE_END.search(line) is not None


def split_at(lines: list[str], start: re.Pattern[str]) -> list[list[str]]:
    """Group lines, starting a new group at every line that matches `start`.

    The line before must end a sentence. That way a number that only happens
    to be at the start of a line ("... Regulation No / 5. ...") is not a cut.
    """
    groups: list[list[str]] = []
    for line in lines:
        table_row = line.startswith("| ")
        if not groups or (start.fullmatch(line) and (table_row or ends_sentence(groups[-1][-1]))):
            groups.append([line])
        else:
            groups[-1].append(line)
    return groups


def fits(text: str) -> bool:
    """True if the text is small enough to be one part."""
    return len(text) <= MAX_CHARS and len(WORD_OR_SYMBOL.findall(text)) <= MAX_WORDS


def split_words(text: str) -> list[str]:
    """Last resort: cut a very long sentence between two words."""
    pieces = [""]
    for word in text.split(" "):
        if pieces[-1] and not fits(f"{pieces[-1]} {word}"):
            pieces.append(word)
        else:
            pieces[-1] = f"{pieces[-1]} {word}".strip()
    return pieces


def natural_pieces(lines: list[str]) -> list[str]:
    """Cut lines into pieces that fit, at the biggest natural break.

    We try the breaks from big to small, and only go smaller when a piece is
    still too long: paragraphs "1.", points "(a)", sentences, words.
    """
    pieces: list[str] = []
    for paragraph in split_at(lines, PARAGRAPH_START):
        if fits(join_lines(paragraph)):
            pieces.append(join_lines(paragraph))
            continue
        for point in split_at(paragraph, POINT_START):
            text = join_lines(point)
            if fits(text):
                pieces.append(text)
                continue
            for sentence in SENTENCE_BREAK.split(text):
                pieces.extend(split_words(sentence))
    return pieces


def pack(pieces: list[str]) -> list[str]:
    """Put pieces together into parts, like books in boxes.

    A piece is never torn: if it does not fit, it starts a new part.
    """
    parts: list[list[str]] = []
    for piece in pieces:
        if parts and fits(" ".join([*parts[-1], piece])):
            parts[-1].append(piece)
        else:
            parts.append([piece])

    # A tiny part gets the last pieces of the part before it, if they fit.
    for before, part in pairwise(parts):
        while (
            len(" ".join(part)) < MIN_CHARS
            and len(" ".join(before[:-1])) >= MIN_CHARS
            and fits(" ".join([before[-1], *part]))
        ):
            part.insert(0, before.pop())
    return [" ".join(part) for part in parts]


def split_long_text(lines: list[str]) -> list[str]:
    """Turn the lines of one Article (or annex, ...) into one or more parts."""
    text = join_lines(lines)
    if fits(text):
        return [text]
    return pack(natural_pieces(lines))


def letters(text: str) -> str:
    """The text without spaces and hyphens, the only things join_lines changes."""
    return text.replace(" ", "").replace("-", "").replace(SOFT_HYPHEN, "")


def find_part_pages(parts: list[str], lines: list[tuple[int, str]]) -> list[tuple[int, int]]:
    """Return the (first page, last page) of every part.

    The parts hold the same letters as the lines, in the same order. So we write
    down the page of every letter, and each part takes as many as it has letters.
    """
    page_of_letter = [page for page, line in lines for _ in letters(line)]
    result = []
    position = 0
    for part in parts:
        end = position + len(letters(part))
        # "or": a part without any letters (only a "-") gets the page we are on.
        pages = page_of_letter[position:end] or page_of_letter[-1:] or [lines[0][0]]
        result.append((pages[0], pages[-1]))
        position = end
    return result


def split_title(lines: list[str]) -> tuple[str, list[str]]:
    """Separate an Article's title from its text: ("Right to erasure", other lines).

    The title is the first line(s), and does not end like a sentence. Older laws
    have no titles; then we return "" and all the lines.
    """
    # Easy case: everything before paragraph "1." is the title.
    for count, line in enumerate(lines[: MAX_TITLE_LINES + 1]):
        if FIRST_PARAGRAPH.fullmatch(line):
            return join_lines(lines[:count]), lines[count:]
        if line.endswith((".", ",", ";", ":")):
            break

    # No "1.": the title is one short line, and the next line starts a sentence.
    if len(lines) < 2:
        return "", lines
    first, second = lines[0], lines[1]
    widest = max(len(line) for line in lines)
    if (
        len(first) < widest * 0.75
        and first[0].isupper()
        and not first.endswith((".", ",", ";", ":", "-", SOFT_HYPHEN))
        and first.split(" ")[-1] not in NOT_LAST_IN_TITLE
        and not second[0].islower()
    ):
        return first, lines[1:]
    return "", lines


def recital_number(line: str, last_recital: str) -> str:
    """Return the number if this line starts a new recital, e.g. "(100)", else "".

    Up to 99 the number is alone on its line. From 100 on it is wider, so the
    PDF prints it on the same line as the text: "(100) In order to ...".
    A sentence can also have "(150)" at the start of a line, so in that style
    we only accept the NEXT number: after (99) it must be (100).
    """
    if RECITAL_LINE.fullmatch(line):
        return line
    match = RECITAL_WITH_TEXT.fullmatch(line)
    if match and last_recital and int(match.group(1)) == int(last_recital.strip("()")) + 1:
        return f"({match.group(1)})"
    return ""


def find_footnotes(
    text: str, page_start: int, page_end: int, footnotes_by_page: dict[int, list[str]]
) -> list[str]:
    """Return the footnotes that `text` refers to.

    A footnote is included when the text contains its number ("[^4]") AND it is
    printed on one of the chunk's pages. Checking the pages too keeps us right
    in laws where footnote numbers start again (for example in an annex).
    """
    refs = set(FOOTNOTE_REF.findall(text))
    found: list[str] = []
    for page in range(page_start, page_end + 1):
        for note in footnotes_by_page.get(page, []):
            number = FOOTNOTE_REF.match(note)
            if number and number.group(1) in refs:
                note_text = join_lines(note.splitlines())
                if note_text not in found:
                    found.append(note_text)
    return found


def load_lines(
    jsonl_path: Path,
) -> tuple[str, list[tuple[int, str]], dict[int, list[str]]]:
    """Read cleaned pages and turn them into one long list of (page_number, line).

    After this, page breaks no longer matter: an Article that starts on
    page 4 and ends on page 5 is just a run of lines.
    Also returns each page's footnotes: {page_number: [footnote, ...]}.
    """
    celex = ""
    lines = []
    footnotes_by_page: dict[int, list[str]] = {}
    with jsonl_path.open(encoding="utf-8") as file:
        for row in file:
            if not row.strip():
                continue
            page = json.loads(row)
            celex = page["celex"]
            for line in page["lines"]:
                lines.append((page["page_number"], line))
            footnotes_by_page[page["page_number"]] = page.get("footnotes", [])
    return celex, lines, footnotes_by_page


def chunk_document(
    celex: str,
    lines: list[tuple[int, str]],
    footnotes_by_page: dict[int, list[str]] | None = None,
) -> list[Chunk]:
    """Walk the lines from top to bottom and cut them into chunks."""
    chunks: list[Chunk] = []
    footnotes_by_page = footnotes_by_page or {}

    part = "preamble"  # which part of the law we are in right now
    section = ""  # the last "SECTION ..." / "CHAPTER ..." title we saw
    heading = "Preamble"
    current_lines: list[tuple[int, str]] = []  # (page_number, line)
    page_start = lines[0][0] if lines else 1  # the page of the current heading
    first_recital = ""
    last_recital = ""

    # A small helper function defined INSIDE chunk_document, so it can read
    # the variables above (part, heading, current_lines, ...) directly.
    def close_chunk() -> None:
        """Save the lines collected so far as one (or more) chunks."""
        if not current_lines:
            return
        title = heading
        text_lines = [line for _, line in current_lines]
        if part == "recitals":
            title = f"Recitals {first_recital}-{last_recital}"
        elif part == "articles" and heading.startswith("Article "):
            name, text_lines = split_title(text_lines)
            if name:
                title = f"{heading} \u2013 {name}"  # "Article 17 – Right to erasure"
        pieces = split_long_text(text_lines)
        # Every part gets its own pages. (The title's lines are no longer in the text.)
        piece_pages = find_part_pages(pieces, current_lines[-len(text_lines) :])
        for number, piece in enumerate(pieces, start=1):
            first_page, last_page = piece_pages[number - 1]
            if number == 1:
                first_page = page_start  # the first part also covers the heading
            chunks.append(
                Chunk(
                    celex=celex,
                    chunk_index=len(chunks),
                    section=section,
                    heading=title if len(pieces) == 1 else f"{title} (part {number})",
                    text=piece,
                    page_start=first_page,
                    page_end=last_page,
                    footnotes=find_footnotes(piece, first_page, last_page, footnotes_by_page),
                )
            )

    def recitals_length() -> int:
        """How long the current group of recitals is."""
        return len(join_lines([line for _, line in current_lines]))

    position = 0
    while position < len(lines):
        page_number, line = lines[position]
        position += 1

        # 1. Signatures: skip everything until an ANNEX starts (or the end).
        if line.startswith("Done at "):
            close_chunk()
            current_lines = []
            part = "signatures"
            continue
        if part == "signatures" and not ANNEX_LINE.fullmatch(line):
            continue

        # 2. "HAVE (or HAS) ADOPTED THIS DIRECTIVE:" means the Articles start now.
        if ADOPTED_START.match(line):
            close_chunk()
            current_lines = []
            page_start = page_number
            part = "articles"
            continue

        # 3. A new recital, "(12)" or "(100) In order to ...", before the Articles.
        number = recital_number(line, last_recital) if part in ("preamble", "recitals") else ""
        if number:
            # Start a new recital chunk if this is the first recital,
            # or if the current group is already big enough.
            if part == "preamble" or recitals_length() >= RECITAL_GROUP_CHARS:
                close_chunk()
                current_lines = []
                page_start = page_number
                first_recital = number
            part = "recitals"
            last_recital = number
            current_lines.append((page_number, line))
            continue

        # 4. A section title like "SECTION II", followed by its name in CAPITALS.
        #    Close the current Article first, so it keeps its OLD section.
        if part == "articles" and SECTION_LINE.fullmatch(line):
            close_chunk()
            current_lines = []
            page_start = page_number
            name_lines = []
            while position < len(lines) and lines[position][1].isupper() \
                    and not ARTICLE_LINE.fullmatch(lines[position][1]):
                name_lines.append(lines[position][1])
                position += 1
            section = f"{line} - {join_lines(name_lines)}" if name_lines else line
            continue

        # 5. A new Article or Annex: close the old chunk, start a new one.
        if ARTICLE_LINE.fullmatch(line) or ANNEX_LINE.fullmatch(line):
            close_chunk()
            current_lines = []
            heading = line.title() if line.startswith("ANNEX") else line
            if line.startswith("ANNEX"):
                part = "annex"
                section = ""
            elif line == "Article 1" and part in ("preamble", "recitals"):
                # Safety net: we missed the "ADOPTED" line, but Article 1 is here.
                part = "articles"
            page_start = page_number
            continue

        # 6. A normal line of text: add it to the current chunk.
        current_lines.append((page_number, line))

    close_chunk()  # don't forget the last chunk
    return chunks


def save_chunks(chunks: list[Chunk], jsonl_path: Path) -> None:
    """Write chunks to a .jsonl file, one chunk per line."""
    with jsonl_path.open("w", encoding="utf-8") as file:
        for chunk in chunks:
            file.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")


def main() -> None:
    """Chunk every cleaned document and print a short report."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for jsonl_path in sorted(INPUT_DIR.glob("*.jsonl")):
        celex, lines, footnotes_by_page = load_lines(jsonl_path)
        chunks = chunk_document(celex, lines, footnotes_by_page)
        save_chunks(chunks, OUTPUT_DIR / jsonl_path.name)

        print(f"\n{jsonl_path.name}: {len(chunks)} chunks")
        for chunk in chunks:
            print(f"  [{chunk.chunk_index}] pp.{chunk.page_start}-{chunk.page_end} "
                  f"{chunk.heading} | {chunk.section} | {len(chunk.text)} chars"
                  f" | {len(chunk.footnotes)} footnotes")


if __name__ == "__main__":
    main()
