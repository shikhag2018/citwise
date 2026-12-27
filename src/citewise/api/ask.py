"""POST /ask: the door to the answer service (like a NestJS controller)."""

from typing import Annotated

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, StringConstraints
from sqlalchemy.exc import SQLAlchemyError

from citewise.llm.answer import answer_question
from citewise.llm.client import LLMError
from citewise.prompts.answer_prompt import Detail, format_pages

router = APIRouter()

# Spaces around the question are removed first, then its length is checked.
Question = Annotated[str, StringConstraints(strip_whitespace=True, min_length=3, max_length=500)]
Reply = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)]


class DetailIn(BaseModel):
    """One question the AI asked back, and the visitor's reply."""

    asked: Annotated[str, StringConstraints(min_length=1, max_length=1000)]
    reply: Reply


class AskRequest(BaseModel):
    """What the visitor sends (like a DTO)."""

    question: Question
    details: list[DetailIn] = Field(default=[], max_length=3)  # empty the first time


class Source(BaseModel):
    number: int  # the [1] in the answer
    law: str  # "PSD2"
    article: str  # "Article 97 – Authentication (part 1)"
    pages: str  # "p. 72"
    url: str  # the law on EUR-Lex
    pdf_url: str  # our own copy, opened on the right page
    text: str  # the words of the law, so the visitor can check


class AskResponse(BaseModel):
    """What the visitor gets back."""

    answer: str
    needs_details: bool  # True: "answer" is a question back. Send the reply in "details".
    sources: list[Source]  # empty when nothing was found


@router.post("/ask")
async def ask(body: AskRequest) -> AskResponse:
    try:
        details = [Detail(asked=item.asked, reply=item.reply) for item in body.details]
        answer = await answer_question(body.question, details)
    except LLMError as error:
        # The real reason goes to our log; the visitor gets a simple message.
        print(f"AI error: {error}")
        raise HTTPException(503, "The AI is busy. Please try again in a minute.") from error
    except (SQLAlchemyError, OSError) as error:
        print(f"Database error: {error}")
        raise HTTPException(503, "The search is not available right now.") from error

    return AskResponse(
        answer=answer.text,
        needs_details=answer.needs_details,
        sources=[
            Source(
                number=number,
                law=hit.short_name,
                article=hit.heading,
                pages=format_pages(hit),
                url=hit.url,
                pdf_url=hit.pdf_url,
                text=hit.text,
            )
            for number, hit in answer.sources.items()
        ],
    )
