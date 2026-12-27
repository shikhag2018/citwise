"""Test the "ask first" step.

Run from the project root:  uv run python scripts/eval_clarify.py
Takes about 3 minutes and 11 of your 100 free Groq requests.

Part 1 (about 1 minute): does it ask when a fact is missing, and stay quiet when not?
Part 2 (about 2 minutes): the visitor replies. Does the AI now answer from the law?
"""

import asyncio

from citewise.db import engine
from citewise.llm.answer import answer_question
from citewise.llm.clarify import front_desk
from citewise.llm.client import LLMError
from citewise.prompts.answer_prompt import Detail, format_pages

INDIAN = "As an Indian, can i open a bank account in EU ?"
SHOULD_ASK = {
    INDIAN: True,
    "Is my crypto company allowed to sell to customers in France?": True,
    "Do I have to report this payment?": True,
    "what is PSD2": False,
    "What is insider dealing?": False,
    "What risk weight applies to exposures to corporates at credit quality step 2?": False,
    "How much of my savings is protected if my bank fails?": False,
    "What is the best pizza topping?": False,
    "How do I unblock my Revolut account?": False,
}
REPLIES = ["Yes, I legally live in Germany.", "No, I live in India."]


async def wait(seconds: int) -> None:
    print(f"\n... NOT finished. Next one in {seconds} seconds ...", flush=True)
    await asyncio.sleep(seconds)


async def main() -> None:
    print("PART 1: does it ask at the right moment?")
    good = 0
    for question, should_ask in SHOULD_ASK.items():
        try:
            asked = (await front_desk(question, [])).ask
        except LLMError as error:
            print(f"NOT RUN  {question}: {error}")
            continue
        ok = (asked is not None) == should_ask
        good += ok
        print(f"{'ok  ' if ok else 'BAD '} {question}\n       -> {asked or 'no question back'}")
        await asyncio.sleep(7)  # Groq's free plan allows 10 requests a minute
    print(f"{good} of {len(SHOULD_ASK)} right")

    print("\nPART 2: does it answer after the reply? Read these two yourself.")
    for reply in REPLIES:
        await wait(60)
        print(f"\nQ: {INDIAN}\nVisitor's reply: {reply}")
        details = [Detail(asked="Do you legally live in an EU country?", reply=reply)]
        try:
            answer = await answer_question(INDIAN, details)
        except LLMError as error:
            print(f"NOT RUN  {error}")
            continue
        print(answer.text)
        for number, hit in answer.sources.items():
            print(f"  [{number}] {hit.short_name}, {hit.heading}, {format_pages(hit)}")

    await engine.dispose()
    print("\nFINISHED")


if __name__ == "__main__":
    asyncio.run(main())
