"""Semantic search: a question in, the closest chunks out."""

import asyncio
import sys
from collections import Counter
from dataclasses import dataclass

from sqlalchemy import Row, Select, or_, select, text

from citewise.db import SessionLocal, engine
from citewise.embedding.embedder import embed_query
from citewise.retrieval.question import find_law, write_out_short_forms
from citewise.vectordb.models import Chunk, Document


@dataclass
class SearchHit:
    """One search result, with everything needed for a citation."""

    short_name: str  # e.g. "PSD2"
    heading: str  # e.g. "Article 97"
    page_start: int
    page_end: int
    distance: float  # 0 = same meaning; bigger = less related
    text: str
    title: str = ""  # e.g. "Payment Services Directive 2"
    date: str = ""  # when the law was adopted, e.g. "2015-11-25"
    url: str = ""  # the law on EUR-Lex, the official EU website
    pdf_url: str = ""  # our own copy, opened on the right page


def closest_chunks(wording: str) -> Select:
    """All chunks with their law's name, closest in meaning first."""
    # cosine_distance(...) becomes the <=> operator in SQL, which our HNSW index uses
    distance = Chunk.embedding.cosine_distance(embed_query(write_out_short_forms(wording)))
    return (
        select(
            Chunk,
            Document.short_name,
            Document.title,
            distance.label("distance"),
            Document.document_date,
            Document.source_url,
            Document.celex,
        )
        .join(Document, Chunk.document_id == Document.id)
        .order_by(distance)
    )


def overview_query(wording: str, law_id: int) -> Select:
    """Where a law says what it is: Article 1 (it always comes before the annexes)."""
    return (
        closest_chunks(wording)
        .where(
            Chunk.document_id == law_id,
            or_(Chunk.heading == "Article 1", Chunk.heading.like("Article 1 %")),
        )
        .order_by(None)  # forget "closest first"...
        .order_by(Chunk.chunk_index)  # ...we want reading order here
        .limit(2)
    )


def merge_lists(lists: list[list[Row]]) -> list[Row]:
    """Merge ranked lists into one (RRF). A chunk gets points for its place in each list,
    so a chunk that is high in both lists beats one that is high in only one."""
    points: dict[int, float] = {}
    row_by_id: dict[int, Row] = {}
    for ranked in lists:
        for place, row in enumerate(ranked, start=1):
            chunk_id = row[0].id
            points[chunk_id] = points.get(chunk_id, 0) + 1 / (60 + place)
            row_by_id.setdefault(chunk_id, row)
    best_first = sorted(points, key=lambda chunk_id: points[chunk_id], reverse=True)
    return [row_by_id[chunk_id] for chunk_id in best_first]


def is_article(row: Row) -> bool:
    return (row[0].heading or "").startswith("Article ")


def reserve_places(closest: list[Row], articles: list[Row], k: int, min_articles: int) -> list[Row]:
    """Pick k chunks, at least min_articles of them Articles, and put the Articles first.

    Articles hold the rules. Recitals only explain them, but often sound more like a
    question, so without reserved places they push the rules out.
    """
    chosen = closest[:k]
    others = [row for row in chosen if not is_article(row)]
    room_for_others = k - max(min_articles, len(chosen) - len(others))
    others = others[:room_for_others]  # the closest ones stay
    return articles[: k - len(others)] + others


def main_law(rows: list[Row]) -> int | None:
    """The law that most of these chunks come from. None if no law appears twice."""
    votes = Counter(row[0].document_id for row in rows)
    if not votes:
        return None
    law_id, count = votes.most_common(1)[0]  # if two laws have the same count: the closest one
    return law_id if count >= 2 else None


def put_first(first: list[Row], rest: list[Row]) -> list[Row]:
    """Both lists after each other, without showing a chunk twice."""
    already = {row[0].id for row in first}
    return first + [row for row in rest if row[0].id not in already]


async def search(
    question: str,
    k: int = 5,
    rewritten: str | None = None,
    min_articles: int = 0,
    same_law_articles: int = 0,
) -> list[SearchHit]:
    """Find the k best chunks for the question.

    rewritten = the same question in legal words. If given, we search with both.
    min_articles = how many of the k places are kept for Articles.
    same_law_articles = how many of those Articles must come from the law that most
    results point to. Needs min_articles. A recital often sounds like the
    question, and the rule it explains is in the same law.
    """
    wordings = [question] if rewritten is None else [question, rewritten]
    # With two wordings we look deeper, so a chunk has a chance to be in both lists.
    depth = k if rewritten is None else max(k, 40)

    async with SessionLocal() as session:
        lists = []
        for wording in wordings:
            result = await session.execute(closest_chunks(wording).limit(depth))
            lists.append(list(result.all()))
        rows = merge_lists(lists)[:k]

        if min_articles > 0:
            # The index normally stops after 40 chunks, and those could all be recitals.
            # This tells it to keep looking until it has enough Articles.
            await session.execute(text("SET LOCAL hnsw.iterative_scan = strict_order"))
            only_articles = closest_chunks(question).where(Chunk.heading.like("Article %"))
            articles = list((await session.execute(only_articles.limit(k))).all())

            law = main_law(rows) if same_law_articles > 0 else None
            if law is not None:
                in_law = only_articles.where(Chunk.document_id == law).limit(same_law_articles)
                articles = put_first(list((await session.execute(in_law)).all()), articles)

            rows = reserve_places(rows, articles, k, min_articles)

        # "What is PSD2?" -> put the start of that law first.
        names = select(Document.id, Document.short_name, Document.title)
        laws = (await session.execute(names)).all()
        law_id = find_law(question, [(law[0], law[1], law[2]) for law in laws])
        if law_id is not None:
            overview = list((await session.execute(overview_query(question, law_id))).all())
            rows = put_first(overview, rows)[:k]

    return [
        SearchHit(
            short_name=short_name,
            heading=chunk.heading,
            page_start=chunk.page_start,
            page_end=chunk.page_end,
            distance=dist,
            text=chunk.text,
            title=title,
            date=str(date),
            url=url,
            pdf_url=f"/laws/{celex}.pdf#page={chunk.page_start}",
        )
        for chunk, short_name, title, dist, date, url, celex in rows
    ]


async def main() -> None:
    question = sys.argv[1]  # the question comes from the command line
    hits = await search(question)
    for number, hit in enumerate(hits, start=1):
        print(f"[{number}] {hit.short_name} - {hit.heading} "
              f"(pp. {hit.page_start}-{hit.page_end})  distance={hit.distance:.3f}")
        print(f"    {hit.text}")
    await engine.dispose()


if __name__ == "__main__":
    asyncio.run(main())
