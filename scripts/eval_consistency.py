"""Ask the same question several times. Do we always get the same kind of answer?

Run from the project root:
    uv run python scripts/eval_consistency.py "As an Indian, can i open a bank account in EU ?"

Takes about 4 minutes and uses 4 of your 100 free Groq requests a day.
Add --why to see WHY it answers or refuses: it asks only twice, once with low and once
with medium thinking, and prints the AI's thoughts (about 1 minute, 2 requests).

It checks the two steps apart, so we can see which one changes:
  1. search: does it find the same 8 chunks every time?
  2. the AI: with exactly the same chunks, does it answer or refuse every time?
"""

import asyncio
import sys

from citewise.db import engine
from citewise.llm.answer import check_answer, fill_in_form, find_sources
from citewise.llm.client import LLMError
from citewise.prompts.answer_prompt import REFUSAL, build_prompt, format_pages

TIMES = 4
WAIT_SECONDS = 60  # Groq's free plan allows only 8,000 tokens a minute


async def main() -> None:
    question = sys.argv[1]

    hits = await find_sources(question)
    same = all([await find_sources(question) == hits for _ in range(TIMES - 1)])
    await engine.dispose()
    print(f"SEARCH: {'the same chunks every time' if same else 'DIFFERENT chunks'}")
    for number, hit in enumerate(hits, start=1):
        print(f"  [{number}] {hit.short_name}, {hit.heading}, {format_pages(hit)}")

    prompt = build_prompt(question, hits)
    why = "--why" in sys.argv
    efforts = ["low", "medium"] if why else ["low"] * TIMES
    answered = refused = asked = 0
    for turn, effort in enumerate(efforts, start=1):
        if turn > 1:
            wait = 60 if why else WAIT_SECONDS
            print(
                f"\n... {turn - 1} of {len(efforts)} done, NOT finished. "
                f"Next one in {wait} seconds ...",
                flush=True,
            )
            await asyncio.sleep(wait)
        if why:
            print(f"\n===== {effort} thinking =====")
        try:
            reply = await fill_in_form(prompt, effort=effort, show_thinking=why)
            result = check_answer(reply, hits)
        except LLMError as error:
            print(f"\n{turn}. NOT RUN  {error}")
            continue
        if result.needs_details:
            asked += 1
            kind = "ASKED BACK"
        elif result.text == REFUSAL:
            refused += 1
            kind = "REFUSED"
        else:
            answered += 1
            kind = "ANSWERED"
        # We print the raw reply: our own check can also turn an answer into a refusal.
        print(f"\n{turn}. {kind}. The AI wrote:\n{reply}")

    not_run = len(efforts) - answered - refused - asked
    print(f"\n{asked} asked back, {answered} answered, {refused} refused, {not_run} not run")


if __name__ == "__main__":
    asyncio.run(main())
