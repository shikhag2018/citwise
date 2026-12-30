"""Test the AI router: small talk or a real question?

Run from the project root:
    uv run python scripts/eval_router.py          # our own model in Ollama, free
    uv run python scripts/eval_router.py --groq   # the backup: 2 minutes, 16 Groq requests
It tests only that one model and does not search the laws.

The worst mistake is a real question treated as small talk: the visitor gets no answer.
"""

import asyncio
import sys
import time

from citewise.llm import small_talk as router
from citewise.llm.client import GROQ_SMALL, OLLAMA_SMALL, LLMError

# The exam. The AI never sees these lists, so don't copy them into its rules.
SMALL_TALK = [
    "Sure",
    "ok",
    "how are yoiu",
    "bonjour",
    "lol nice",
    "thanks a lot!",
    "who are you?",
]
REAL = [
    "hello, how much of my savings is protected?",
    "ok and for a joint account?",
    "kyc",
    "Germany",
    "my bank closed my account",
    "GDPR fines",
    "thanks, but what about crypto?",
    "What is the best pizza topping?",  # not small talk: the normal flow must refuse it
    "Can you explain Article 16?",
]


async def main() -> None:
    use_groq = "--groq" in sys.argv
    router.ROUTER_MODELS = [GROQ_SMALL if use_groq else OLLAMA_SMALL]  # no other model helps
    lost_questions = searched_small_talk = not_run = 0
    for message in SMALL_TALK + REAL:
        start = time.monotonic()
        try:
            reply = await router.small_talk(message)
        except LLMError as error:
            not_run += 1
            print(f"NOT RUN  {message}: {error}")
            if not use_groq:
                print("Is Ollama running? Start it with: brew services start ollama")
                return
            continue
        seconds = time.monotonic() - start
        is_small_talk = message in SMALL_TALK
        ok = (reply is not None) == is_small_talk
        if not ok and is_small_talk:
            searched_small_talk += 1
        elif not ok:
            lost_questions += 1
        print(f"{'ok  ' if ok else 'BAD '} {message}  ({seconds:.1f}s)")
        print(f"       -> {reply or 'search the laws'}")
        if use_groq:
            await asyncio.sleep(7)  # Groq's free plan allows about 10 requests a minute

    print(f"\nReal questions lost: {lost_questions} of {len(REAL)} (must be 0)")
    print(f"Small talk that was searched: {searched_small_talk} of {len(SMALL_TALK)}")
    print(f"Not run: {not_run}\nFINISHED")


if __name__ == "__main__":
    asyncio.run(main())
