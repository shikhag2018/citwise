"""Ask the real AI 15 questions and check its answers.

Run from the project root:  uv run python scripts/eval_answers.py
Takes about 16 minutes: it waits between questions, because Groq's free plan
allows only 8,000 tokens a minute. It uses 15 of your 100 free requests a day.

8 questions have an answer in our laws: the right Article must be cited.
Three of them are real visitor questions that went wrong.
7 don't: the AI must refuse, not ask something back.
If the AI asks something back, we reply "I don't know" and judge the answer after that.
Every question back costs one more request and 60 seconds.
A PASS does not prove that every word is right, so read the answers too.
"""

import asyncio

from eval_search import is_right, load_questions

from citewise.db import engine
from citewise.llm.answer import answer_question
from citewise.llm.client import LLMError
from citewise.prompts.answer_prompt import REFUSAL, Detail, format_pages

ANSWERABLE = [4, 6, 8, 15, 18]  # ids in evals/golden_set.jsonl
WAIT_SECONDS = 60


async def main() -> None:
    questions = load_questions("visitor")
    questions += [
        q for q in load_questions("tune") if q["id"] in ANSWERABLE or not q["expected"]
    ]
    passed = failed = not_run = 0

    for position, item in enumerate(questions):
        if position > 0:
            await asyncio.sleep(WAIT_SECONDS)
        print(f"\nQ: {item['question']}")
        try:
            answer = await answer_question(item["question"])
            if answer.needs_details and item["expected"]:
                print(f"ASKED BACK  {answer.text}")
                await asyncio.sleep(WAIT_SECONDS)
                details = [Detail(asked=answer.text, reply="I don't know.")]
                answer = await answer_question(item["question"], details)
        except LLMError as error:
            not_run += 1
            print(f"NOT RUN  {error}")
            continue

        if item["expected"]:
            ok = any(is_right(hit, item["expected"]) for hit in answer.sources.values())
        else:
            ok = answer.text == REFUSAL
        passed += ok
        failed += not ok

        print(f"{'PASS' if ok else 'FAIL'}  {answer.text}")
        for number, hit in answer.sources.items():
            print(f"      [{number}] {hit.short_name}, {hit.heading}, {format_pages(hit)}")

    await engine.dispose()
    print(f"\n{passed} passed, {failed} failed, {not_run} not run")


if __name__ == "__main__":
    asyncio.run(main())
