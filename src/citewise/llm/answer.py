"""Question in, answer with sources out:
is a fact missing? -> search -> prompt -> AI -> check the sources.

Try it:  uv run python -m citewise.llm.answer "What is insider dealing?"
"""

import asyncio
import json
import re
import sys
from dataclasses import dataclass
from typing import Any

from citewise.db import engine
from citewise.llm.clarify import Message, front_desk
from citewise.llm.client import LLMError, ask_llm
from citewise.llm.small_talk import small_talk
from citewise.prompts.answer_prompt import (
    ANSWER_FORM,
    REFUSAL,
    RULES,
    Detail,
    build_prompt,
    format_pages,
)
from citewise.retrieval.search import SearchHit, search

# In our test, the right Article was in the top 5 for 14 of 20 questions,
# and in the top 8 for 18 of 20. More sources also use up the free limit faster.
SOURCES_FOR_AI = 8

# The AI writes its thinking and quotes before the answer, so it needs more room.
MAX_REPLY_TOKENS = 3000

# At least 5 of those 8 must be Articles, because they hold the rules.
# In our test this raised the top 8 from 25 to 27 of 38 questions, and none got worse.
ARTICLES_FOR_AI = 5

# 3 of those 5 come from the law that most results point to (right law, wrong page).
# In our test the score stayed at 27 of 38 (one question gained, one lost), but it finds
# the rule for a real visitor question that failed before.
SAME_LAW_ARTICLES = 3


@dataclass
class Answer:
    text: str
    sources: dict[int, SearchHit]  # only the ones the AI used, e.g. {1: PSD2 Article 97}
    needs_details: bool = False  # True: the text is a question back to the visitor
    question: str = ""  # the complete question that we searched for and answered


# "(source 3)", "(source 3, source 7)" or "(sources 3 and 7)"
SOURCE_WORDS = r"\(sources? \d+(?:(?:,| and|;) (?:sources? )?\d+)*\)"


def tidy_citations(text: str) -> str:
    """Write every citation as [3]. The AI writes [3, Article 16 ...], and the list of
    sources below the answer already shows the Article and the page."""
    text = text.replace("【", "[").replace("】", "]")
    text = re.sub(r"\bsource_id\s*[=:]?\s*", "", text)  # [source_id=6, ...] -> [6, ...]
    # (source 3, source 7) -> [3][7]
    text = re.sub(
        SOURCE_WORDS,
        lambda match: "".join(f"[{number}]" for number in re.findall(r"\d+", match[0])),
        text,
        flags=re.IGNORECASE,
    )
    # [1, 2] -> [1][2]
    text = re.sub(
        r"\[(\d+(?:\s*,\s*\d+)+)\]",
        lambda match: "".join(f"[{number}]" for number in re.findall(r"\d+", match[1])),
        text,
    )
    # [1, Article 16; 3, Article 4] -> [1][3]
    return re.sub(
        r"\[(\d+\s*[,†][^\]]*)\]",
        lambda match: "".join(
            f"[{number}]" for number in re.findall(r"(?:^|;)\s*(\d+)\s*[,†]", match[1])
        ),
        text,
    )


def simplify(text: str) -> str:
    """Only small letters and digits, so spaces and quote marks can't cause a difference."""
    return re.sub(r"[\W_]+", "", text.lower())


def quote_is_real(quote: str, source: str) -> bool:
    """Is this quote really in the law? If the AI left words out with "...", every piece
    must be there, in the same order."""
    pieces = [simplify(piece) for piece in re.split(r"\.{3}|…", quote)]
    pieces = [piece for piece in pieces if piece]
    rest = simplify(source)
    for piece in pieces:
        before, found, rest = rest.partition(piece)
        if not found:
            return False
    return len("".join(pieces)) >= 20  # a few words prove nothing


def quoted_sources(filled_in: dict, hits: list[SearchHit]) -> list[int]:
    """The numbers of the sources that the AI quoted correctly."""
    numbers = []
    for excerpt in filled_in["step2_excerpts"]:
        digits = re.sub(r"\D", "", excerpt["source_id"])
        number = int(digits) if digits else 0
        if 1 <= number <= len(hits) and quote_is_real(excerpt["quote"], hits[number - 1].text):
            numbers.append(number)
    return sorted(set(numbers))


def visitor_answer(filled_in: dict) -> str:
    """The part of the form for the visitor. The other fields make the AI
    work carefully, but the visitor doesn't need them."""
    parts = [filled_in["step5_answer"].strip()]
    for label, field in (("Conditions", "step6_conditions"), ("Not covered", "step7_not_covered")):
        text = filled_in[field].strip()
        if text and text.rstrip(".") not in ("None", "Nothing identified"):
            parts.append(f"**{label}:** {text}")
    return tidy_citations("\n\n".join(parts))


def check_answer(reply: str, hits: list[SearchHit]) -> Answer:
    """Keep the answer only if it has at least one real source."""
    try:
        filled_in = json.loads(reply)
        if filled_in["step4_status"] == "NOT_FOUND":
            return Answer(text=REFUSAL, sources={})
        text = visitor_answer(filled_in)
        quoted = quoted_sources(filled_in, hits)
    except (ValueError, KeyError, TypeError, AttributeError) as error:
        raise LLMError("The AI did not fill in the reply form correctly") from error

    cited = {int(number) for number in re.findall(r"\[(\d+)\]", text)}
    real = {number for number in cited if 1 <= number <= len(hits)}
    for made_up in cited - real:  # e.g. [9] when we only sent 8 sources
        text = text.replace(f"[{made_up}]", "")

    # The AI sometimes forgets the [3] in its answer, but did quote the law in the form.
    # We checked that those quotes are real, so we name these sources ourselves.
    if not real and quoted:
        real = set(quoted)
        text += "\n\n**Based on:** " + "".join(f"[{number}]" for number in quoted)

    if REFUSAL in text or not real:
        return Answer(text=REFUSAL, sources={})
    return Answer(text=text, sources={number: hits[number - 1] for number in sorted(real)})


async def find_sources(question: str) -> list[SearchHit]:
    """The chunks the AI gets to read."""
    return await search(
        question,
        k=SOURCES_FOR_AI,
        min_articles=ARTICLES_FOR_AI,
        same_law_articles=SAME_LAW_ARTICLES,
    )


async def fill_in_form(prompt: str, **options: Any) -> str:
    """Ask the AI to fill in the reply form. The tests use this too, with other options."""
    return await ask_llm(RULES, prompt, max_tokens=MAX_REPLY_TOKENS, form=ANSWER_FORM, **options)


async def answer_question(
    question: str,
    details: list[Detail] | None = None,
    history: list[Message] | None = None,
) -> Answer:
    """The whole flow. POST /ask and the web page both call this.

    We keep nothing between two calls, so the caller sends the memory along:
    history = the chat so far (the web page).
    details = what we asked back, with the visitor's replies (POST /ask).
    """
    understood = ""  # what we show as "I understood: ..."
    if not details:
        history = history or []
        # The AI router: "hi" or "sure" gets a friendly reply, no search. Not while we wait for
        # a reply to our own question, because then "ok" can be that reply.
        if not (history and history[-1].asks_back):
            friendly = await small_talk(question, history)
            if friendly is not None:
                return Answer(text=friendly, sources={})
        desk = await front_desk(question, history)
        if desk.ask is not None:
            return Answer(text=desk.ask, sources={}, needs_details=True, question=desk.question)
        if desk.open_question:
            # A reply like "No" means nothing without our question. So the AI gets all three:
            # the visitor's question, what we asked, and the reply.
            details = [Detail(asked=history[-1].text, reply=question)]
            # We search with the visitor's question alone. Adding the reply ("...? Yes")
            # pushed the right Article out of the 8 sources (Dec 27).
            question = desk.open_question
        else:
            question = understood = desk.question

    hits = await find_sources(question)
    used = ", ".join(f"{hit.short_name} {hit.heading.split(' – ')[0]}" for hit in hits)
    print(f"Sources for the AI: {used}", flush=True)  # not the question: that is private
    prompt = build_prompt(question, hits, details)
    reply = await fill_in_form(prompt)
    answer = check_answer(reply, hits)
    answer.question = understood
    return answer


async def main() -> None:
    try:
        answer = await answer_question(sys.argv[1])
        print(answer.text)
        for number, hit in answer.sources.items():
            print(f"  [{number}] {hit.short_name}, {hit.heading}, {format_pages(hit)}")
    except LLMError as error:
        print(f"Problem: {error}")
    finally:
        await engine.dispose()


if __name__ == "__main__":
    asyncio.run(main())
