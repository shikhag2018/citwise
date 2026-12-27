"""Give every chunk in the database its vector."""

import asyncio

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from citewise.db import SessionLocal, engine
from citewise.embedding.embedder import embed_passages
from citewise.vectordb.models import Chunk, Document

BATCH_SIZE = 64  # how many chunks we embed and save at a time


def text_for_embedding(short_name: str, title: str, heading: str, text: str) -> str:
    """Put a short label in front of the chunk, so its vector knows which law it is from."""
    return f"{short_name} ({title}) - {heading}: {text}"


async def embed_next_batch(session: AsyncSession) -> int:
    """Embed up to BATCH_SIZE chunks that have no vector yet. Returns how many."""
    query = (
        select(Chunk, Document.short_name, Document.title)
        .join(Document, Chunk.document_id == Document.id)
        .where(Chunk.embedding.is_(None))  # only chunks without a vector
        .order_by(Chunk.document_id, Chunk.chunk_index)  # law by law, in reading order
        .limit(BATCH_SIZE)
    )
    rows = (await session.execute(query)).all()
    if not rows:
        return 0  # nothing left to do

    # Show what we are working on: the first and the last chunk of this batch.
    for label, (chunk, short_name, _) in (("from", rows[0]), ("to  ", rows[-1])):
        heading = (chunk.heading or "")[:60]
        print(f"  {label} {short_name} #{chunk.chunk_index}: {heading}", flush=True)

    texts = [text_for_embedding(short_name, title, chunk.heading, chunk.text)
             for chunk, short_name, title in rows]
    vectors = embed_passages(texts)

    for (chunk, _, _), vector in zip(rows, vectors, strict=True):
        chunk.embedding = vector  # just change the field; commit saves it

    await session.commit()
    return len(rows)


async def count_missing(session: AsyncSession) -> int:
    """How many chunks still have no vector."""
    query = select(func.count()).select_from(Chunk).where(Chunk.embedding.is_(None))
    return (await session.execute(query)).scalar_one()


async def main() -> None:
    total = 0
    async with SessionLocal() as session:
        missing = await count_missing(session)
        print(f"{missing} chunks to embed, {BATCH_SIZE} at a time")
        while True:
            done = await embed_next_batch(session)
            if done == 0:
                break
            total += done
            print(f"embedded {total}/{missing} ({100 * total // missing}%)", flush=True)
    await engine.dispose()
    print(f"Done: {total} chunks embedded")


if __name__ == "__main__":
    asyncio.run(main())
