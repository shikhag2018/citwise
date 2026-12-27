"""Translate an everyday question into the words that EU laws use.

Try it:  uv run python -m citewise.llm.rewrite "The bank raised its fees without asking me"
"""

import asyncio
import sys

from citewise.llm.client import LLMError, ask_llm

# The examples are NOT in our test questions. If they were, the test would be cheating.
REWRITE_RULES = """You help a search engine for EU banking and finance laws.
Rewrite the visitor's question in the words such a law would use.

Rules:
1. Reply with one line of at most 25 words. No explanation, no quotes.
2. Do not answer the question. Do not name laws or Article numbers.
3. Keep the meaning. Do not add new topics.
4. If it is not about banking, finance, data or technology rules, repeat it unchanged.

Examples:
The bank raised its fees without asking me
changes to the framework contract, charges, prior notice to the payment service user
Can I see what a company knows about me?
right of access by the data subject to personal data held by the controller"""


def clean_reply(reply: str) -> str:
    """Make it one line, and never very long."""
    return " ".join(reply.split())[:300]


async def rewrite_question(question: str) -> str:
    """Everyday words in, legal words out. If the AI fails, use the question as it is."""
    try:
        reply = await ask_llm(REWRITE_RULES, question, max_tokens=500)
    except LLMError as error:
        print(f"Rewrite skipped: {error}")
        return question
    return clean_reply(reply)


async def main() -> None:
    print(await rewrite_question(sys.argv[1]))


if __name__ == "__main__":
    asyncio.run(main())
