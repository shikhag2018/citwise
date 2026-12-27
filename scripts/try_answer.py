"""Find out which setup answers a real question. It stops at the first one that works.

Run from the project root:  uv run python scripts/try_answer.py
Uses 1 to 3 of your 100 free Groq requests and takes a few seconds to 3 minutes.

The visitor has already told us where they live, because the app will ask that first.
"""

import asyncio

from citewise.db import engine
from citewise.llm.answer import check_answer, fill_in_form, find_sources
from citewise.llm.client import LLMError, Model
from citewise.prompts.answer_prompt import Detail, build_prompt, format_pages

QUESTION = "As an Indian, can i open a bank account in EU ?"
DETAILS = [
    Detail(asked="Do you legally live in an EU country?", reply="Yes, I legally live in Germany.")
]
SETUPS = [
    ("openai/gpt-oss-120b", "low"),
    ("openai/gpt-oss-120b", "medium"),
    ("qwen/qwen3.8-27b", ""),
]
WAIT_SECONDS = 60


async def works(model: str, effort: str, prompt: str, hits: list) -> bool:
    try:
        raw = await fill_in_form(prompt, models=[Model("groq", model)], effort=effort)
        answer = check_answer(raw, hits)
    except LLMError as error:
        print(f"NO ANSWER: {error}")
        return False
    print(f"The AI's form:\n{raw}\n\nWhat the visitor sees:\n{answer.text}")
    for number, hit in answer.sources.items():
        print(f"  [{number}] {hit.short_name}, {hit.heading}, {format_pages(hit)}")
    # The rule is in the Payment Accounts Directive, so that must be cited.
    return any(hit.short_name == "PAD" for hit in answer.sources.values())


async def main() -> None:
    hits = await find_sources(QUESTION)
    await engine.dispose()
    prompt = build_prompt(QUESTION, hits, DETAILS)

    for number, (model, effort) in enumerate(SETUPS, start=1):
        if number > 1:
            print(f"\n... trying the next one in {WAIT_SECONDS} seconds ...", flush=True)
            await asyncio.sleep(WAIT_SECONDS)
        name = f"{model} {effort}".strip()
        print(f"\n===== {number} of {len(SETUPS)}: {name} =====", flush=True)
        if await works(model, effort, prompt, hits):
            print(f"\nFINISHED. THIS ONE WORKS: {name}")
            return
    print("\nFINISHED. None of them worked.")


if __name__ == "__main__":
    asyncio.run(main())
