"""Score the search on questions with known answers.

Run from the project root:  uv run python scripts/eval_search.py
Read-only: it only reads the database.

Add --rewrite to also search with the question in legal words, written by the AI.
The first time this asks Groq once per question and takes about 5 minutes. The
rewrites are saved in evals/rewrites.json, so the next runs are quick and free.

Add --articles to test keeping 5 of the 8 places for Articles. Look at hit@8 there:
only the 8 chunks that the AI would read are searched.

Add --same-law to test one step more: 3 of those 5 Articles come from the law that most
results point to. Compare hit@8 with --articles (27 of 38 on Dec 26).

It uses the 38 "tune" questions that have an answer in our laws.
The other 10 are the final exam: run them with --final only when all search changes
are done. If we looked at them earlier, we would start fitting the search to its own test.

  hit@5  share of questions with a right Article in the top 5 results
  hit@8  the same for the top 8, which is what the AI gets to read
  MRR    how high the first right result is: 1st = 1, 2nd = 1/2, 3rd = 1/3 ...
"""

import asyncio
import json
import sys
from pathlib import Path

from citewise.db import engine
from citewise.llm.client import LLMError, ask_llm
from citewise.llm.rewrite import REWRITE_RULES, clean_reply
from citewise.retrieval.search import SearchHit, search

GOLDEN_SET = Path("evals/golden_set.jsonl")
REWRITES = Path("evals/rewrites.json")
DEPTH = 20  # how many results we look at


def is_right(hit: SearchHit, expected: list[dict]) -> bool:
    """True if this result is (a part of) one of the expected Articles.

    The pages must match too: tables at the back of some laws also have
    chunks called "Article 8", but they do not contain the rule.
    """
    for answer in expected:
        first_page, last_page = answer["pages"]
        same_article = hit.heading == answer["article"] or hit.heading.startswith(
            answer["article"] + " "
        )
        if (
            hit.short_name == answer["law"]
            and same_article
            and first_page <= hit.page_start <= last_page
        ):
            return True
    return False


def load_questions(wanted_set: str) -> list[dict]:
    """Read the questions of one set ("tune" or "final"), one JSON per line."""
    lines = GOLDEN_SET.read_text(encoding="utf-8").splitlines()
    return [q for q in map(json.loads, lines) if q["set"] == wanted_set]


def load_rewrites() -> dict[str, str]:
    return json.loads(REWRITES.read_text(encoding="utf-8")) if REWRITES.exists() else {}


def save_rewrites(rewrites: dict[str, str]) -> None:
    text = json.dumps(rewrites, ensure_ascii=False, indent=2)
    REWRITES.write_text(text + "\n", encoding="utf-8")


async def get_rewrites(questions: list[str]) -> dict[str, str]:
    """The question in legal words, for every question. Asks the AI only for new ones."""
    rewrites = load_rewrites()
    new = [question for question in questions if question not in rewrites]
    for number, question in enumerate(new, start=1):
        try:
            reply = await ask_llm(REWRITE_RULES, question, max_tokens=500)
        except LLMError as error:
            sys.exit(f"Stopped at {number}/{len(new)}: {error}\nRun it again to continue.")
        rewrites[question] = clean_reply(reply)
        save_rewrites(rewrites)  # after each one, so nothing is lost if we have to stop
        print(f"rewrote {number}/{len(new)}: {question}\n    -> {rewrites[question]}", flush=True)
        await asyncio.sleep(7)  # Groq's free plan allows 10 requests a minute
    return rewrites


async def main() -> None:
    wanted_set = "final" if "--final" in sys.argv else "tune"
    questions = load_questions(wanted_set)
    depth, min_articles = (8, 5) if "--articles" in sys.argv else (DEPTH, 0)
    same_law = 0
    if "--same-law" in sys.argv:
        depth, min_articles, same_law = 8, 5, 3
    rewrites: dict[str, str] = {}
    if "--rewrite" in sys.argv:
        rewrites = await get_rewrites([item["question"] for item in questions])

    ranks: dict[str, list[int | None]] = {"legal": [], "everyday": []}
    first_twenty: list[int | None] = []  # the questions behind the first score, 14 of 20
    closest: dict[bool, list[float]] = {True: [], False: []}  # answerable? -> distances

    for item in questions:
        question = item["question"]
        hits = await search(
            question,
            k=depth,
            rewritten=rewrites.get(question),
            min_articles=min_articles,
            same_law_articles=same_law,
        )
        answerable = bool(item["expected"])
        closest[answerable].append(min(hit.distance for hit in hits))
        if not answerable:
            continue
        rank = next((n for n, h in enumerate(hits, 1) if is_right(h, item["expected"])), None)
        ranks[item["style"]].append(rank)
        if item["id"] <= 40:
            first_twenty.append(rank)
        mark = "ok  " if rank and rank <= 5 else "MISS"
        place = f"#{rank}" if rank else f">{depth}"
        first = f"{hits[0].short_name} {hits[0].heading[:40]}"
        print(f"{mark} {place:>4}  {item['question']}")
        if mark == "MISS":
            print(f"            first result was: {first}")
            if question in rewrites:
                print(f"            searched with: {rewrites[question]}")

    print("\nReal visitor questions (not in the score):")
    for item in load_questions("visitor"):
        hits = await search(
            item["question"], k=depth, min_articles=min_articles, same_law_articles=same_law
        )
        rank = next((n for n, h in enumerate(hits, 1) if is_right(h, item["expected"])), None)
        print(f"     {f'#{rank}' if rank else f'>{depth}':>4}  {item['question']}")
    await engine.dispose()

    groups = [*ranks.items(), ("all", ranks["legal"] + ranks["everyday"])]
    if wanted_set == "tune":
        groups.append(("first 20", first_twenty))
    print(f"\n{wanted_set} questions   hit@5   hit@8   MRR")
    for name, group in groups:
        top5 = sum(1 for rank in group if rank and rank <= 5)
        top8 = sum(1 for rank in group if rank and rank <= 8)
        mrr = sum(1 / rank for rank in group if rank) / len(group)
        print(f"  {name:<13} {top5:>3}/{len(group):<3} {top8:>3}/{len(group):<3} {mrr:.2f}")

    print("\nDistance of the closest result (lower = closer):")
    print(f"  answerable    {min(closest[True]):.2f} to {max(closest[True]):.2f}")
    print(f"  unanswerable  {min(closest[False]):.2f} to {max(closest[False]):.2f}")


if __name__ == "__main__":
    asyncio.run(main())
