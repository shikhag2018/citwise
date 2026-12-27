"""Run the whole ingest for every law: extract -> clean -> chunk -> save.

Run from the project root:  uv run python -m citewise.ingestion.run
Each step reuses the function from its own module; nothing is written to
data/processed here, the pages and chunks go straight to Postgres.

Reading PDFs is heavy work for the processor, so several laws are read at the
same time, each in its own process (a "worker"). Only this main process saves.
"""

import asyncio
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import current_process
from pathlib import Path

from citewise.chunking.chunk import Chunk, chunk_document
from citewise.db import engine
from citewise.ingestion.clean import clean_page
from citewise.ingestion.extract import Document, extract_pdf, find_pdfs
from citewise.ingestion.save import save_document


def count_workers() -> int:
    """How many PDFs to read at the same time on THIS computer.

    About a third of the processor cores: faster than one at a time, but the
    computer stays cool and usable. A small computer still gets 1 worker.
    """
    cores = os.process_cpu_count() or 1
    return max(1, cores // 3)


def build_chunks(doc_info: Document, pdf_path: Path) -> list[Chunk]:
    """Extract, clean and chunk one PDF. This runs inside a worker."""
    worker = current_process().name.split("-")[-1]  # "SpawnProcess-2" -> "2"
    print(f"[worker {worker}] started  {doc_info.short_name}", flush=True)
    pages = extract_pdf(doc_info, pdf_path)
    clean_pages = [
        clean_page(doc_info.celex, page.page_number, page.page_content, page.footnotes)
        for page in pages
    ]
    # chunk_document wants one long list of (page_number, line), like chunk.load_lines makes,
    # plus each page's footnotes so every chunk can keep the ones it refers to.
    lines = [(page.page_number, line) for page in clean_pages for line in page.lines]
    footnotes_by_page = {page.page_number: page.footnotes for page in clean_pages}
    chunks = chunk_document(doc_info.celex, lines, footnotes_by_page)
    print(f"[worker {worker}] finished {doc_info.short_name}: {len(chunks)} chunks", flush=True)
    return chunks


async def main() -> None:
    total_docs = 0
    total_chunks = 0
    # Biggest files first, so no worker is left alone with a huge law at the end.
    pdfs = sorted(find_pdfs(), key=lambda pdf: pdf[1].stat().st_size, reverse=True)
    workers = count_workers()
    print(f"Reading {len(pdfs)} PDFs with {workers} workers")
    pool = ProcessPoolExecutor(workers)
    try:
        # submit() hands a law to a worker. We remember which law each job is for.
        jobs = {pool.submit(build_chunks, *pdf): pdf for pdf in pdfs}
        for job in as_completed(jobs):  # whichever law is ready first
            doc_info, pdf_path = jobs[job]
            try:
                chunks = job.result()
            except Exception as error:
                error.add_note(f"While reading {pdf_path.name}")  # say which PDF is broken
                raise
            if not chunks:
                print(f"No text found, skipped: {pdf_path.name}")
                continue
            saved = await save_document(doc_info, chunks)
            total_docs += 1
            total_chunks += saved
            progress = f"[saved {total_docs}/{len(pdfs)}]"
            print(f"{progress} {doc_info.short_name}: {saved} chunks", flush=True)
    finally:
        pool.shutdown(cancel_futures=True)  # after an error, don't start more laws
        await engine.dispose()  # close the connection pool cleanly

    print(f"\nDone: {total_docs} laws, {total_chunks} chunks saved.")


if __name__ == "__main__":
    asyncio.run(main())
