"""Talk to the AI: text in, text out. If one model is busy, the next one takes over.

Check which models work (1 small request each):
    uv run python -m citewise.llm.client
"""

import asyncio
import time
from dataclasses import dataclass

import httpx
from pydantic import SecretStr

from citewise.config import settings

SECONDS_PER_MODEL = 25  # no answer by then? Try the next model
SECONDS_FOR_OLLAMA = 10  # enough to load the model into memory the first time


class LLMError(Exception):
    """The AI could not answer. The message says why, in plain words."""

    def __init__(self, message: str, rest: float = 0) -> None:
        super().__init__(message)
        self.rest = rest  # don't try this model again for so many seconds


@dataclass(frozen=True)  # frozen = can't change, so we can use it as a key in a dict
class Model:
    provider: str
    name: str

    def __str__(self) -> str:
        return f"{self.provider}: {self.name}"


# All speak the same "language" (the OpenAI format), so one function can call them all.
URLS = {
    "groq": "https://api.groq.com/openai/v1/chat/completions",
    "cerebras": "https://api.cerebras.ai/v1/chat/completions",
    "ollama": settings.ollama_url.rstrip("/") + "/v1/chat/completions",
}
KEYS = {
    "groq": settings.groq_api_key,
    "cerebras": settings.cerebras_api_key,
    # Ollama needs no real key. No address = no "key" = the model is skipped.
    "ollama": SecretStr("ollama" if settings.ollama_url else ""),
}

GROQ_LARGE = Model("groq", settings.llm_model)
GROQ_SMALL = Model("groq", "openai/gpt-oss-20b")
GROQ_QWEN = Model("groq", "qwen/qwen3.8-27b")
CEREBRAS_LARGE = Model("cerebras", "gpt-oss-120b")  # the same model as GROQ_LARGE

OLLAMA_SMALL = Model("ollama", settings.ollama_model)  # on our own computer

# The order we try them in. Models without a key are skipped.
# GROQ_SMALL is not here: it said "I could not find this" without looking for a rule (Dec 27).
# "Please try again in a minute" is better than a wrong answer.
ANSWER_MODELS = [GROQ_LARGE, CEREBRAS_LARGE, GROQ_QWEN]
# Easy work goes to the small model first, so the large one is kept for the answers.
SMALL_JOB_MODELS = [GROQ_SMALL, GROQ_QWEN, CEREBRAS_LARGE, GROQ_LARGE]
# The router reads every message, so it uses our own model. Is Ollama off? Then Groq does it.
ROUTER_MODELS = [OLLAMA_SMALL, *SMALL_JOB_MODELS]

# Models that hit their limit rest for a while: model -> the time it may work again.
resting_until: dict[Model, float] = {}


def get_key(model: Model) -> str:
    return KEYS[model.provider].get_secret_value().strip()


async def ask_one(
    model: Model,
    system: str,
    user: str,
    max_tokens: int,
    effort: str = "low",
    show_thinking: bool = False,
    form: dict | None = None,
) -> str:
    """Ask one model, once."""
    local = model.provider == "ollama"
    body = {
        "model": model.name,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "temperature": 0,  # 0 = stick to the most likely words, don't get creative
        "seed": 42,  # same question -> same answer, as far as possible (not guaranteed)
        # An upper limit for the length of the reply. Ollama has another name for it.
        "max_tokens" if local else "max_completion_tokens": max_tokens,
    }
    if "gpt-oss" in model.name:
        body["reasoning_effort"] = effort  # low = faster, and uses less of the free limit
    if form is not None:
        body["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "reply", "strict": True, "schema": form},
        }

    headers = {"Authorization": f"Bearer {get_key(model)}"}
    seconds = SECONDS_FOR_OLLAMA if local else SECONDS_PER_MODEL
    try:
        async with httpx.AsyncClient(timeout=seconds) as client:
            response = await client.post(URLS[model.provider], json=body, headers=headers)
    except httpx.TimeoutException as error:
        raise LLMError(f"no answer within {seconds} seconds", rest=60) from error
    except httpx.HTTPError as error:
        raise LLMError(f"could not connect ({type(error).__name__})", rest=60) from error

    if response.status_code == 401:
        raise LLMError("the key was not accepted, check it in .env", rest=3600)
    if response.status_code == 429:
        try:
            wait = float(response.headers.get("retry-after", 60))
        except ValueError:
            wait = 60
        raise LLMError(f"limit reached, free again in {wait:.0f} seconds", rest=wait)
    if response.status_code >= 500:
        raise LLMError(f"the provider has a problem ({response.status_code})", rest=60)
    if response.status_code != 200:
        raise LLMError(f"error {response.status_code}: {response.text[:300]}")

    data = response.json()
    choice = data["choices"][0]
    message = choice["message"]
    if show_thinking:
        print(f"The AI thought:\n{message.get('reasoning') or '(not sent)'}\n")
    answer = message.get("content")
    if not answer:
        # "length" = it ran out of room, "stop" = it thought it was finished
        reason = choice.get("finish_reason")
        used = data.get("usage", {}).get("completion_tokens")
        raise LLMError(
            f"empty reply (finish_reason={reason}, tokens written={used} of {max_tokens})"
        )
    return answer


async def ask_llm(
    system: str,
    user: str,
    max_tokens: int = 1500,
    effort: str = "low",
    show_thinking: bool = False,
    form: dict | None = None,
    models: list[Model] | None = None,
) -> str:
    """Send the rules (system) and the question (user), return the AI's reply.

    Tries the models one by one, until one answers.

    effort = how long the AI thinks first: low, medium or high.
    show_thinking = print those thoughts. Only for our tests, never for visitors.
    form = a JSON schema. The reply is then JSON that fits it.
    models = which models to try, in this order.
    """
    usable = [model for model in models or ANSWER_MODELS if get_key(model)]
    if not usable:
        raise LLMError("No AI key found. Add a line GROQ_API_KEY=... to .env")

    for model in usable:
        if resting_until.get(model, 0) > time.monotonic():
            continue  # it told us to wait, so don't waste time on it
        try:
            answer = await ask_one(model, system, user, max_tokens, effort, show_thinking, form)
        except LLMError as error:
            print(f"AI switch: {model} failed, {error}", flush=True)
            if error.rest > 0:
                resting_until[model] = time.monotonic() + error.rest
            continue
        print(f"AI used: {model}", flush=True)
        return answer

    # Nobody could answer. Tell the caller when the first model is free again.
    waits = [resting_until.get(model, 0) - time.monotonic() for model in usable]
    wait = max(1, min(waits))
    raise LLMError(f"All {len(usable)} models are busy or failed", rest=wait)


async def main() -> None:
    """Say hello to every model, with a form, because the app needs forms too."""
    form = {
        "type": "object",
        "properties": {"hello": {"type": "string"}},
        "required": ["hello"],
        "additionalProperties": False,
    }
    for model in [*ANSWER_MODELS, GROQ_SMALL, OLLAMA_SMALL]:
        if not get_key(model):
            print(f"no key   {model}")
            continue
        try:
            reply = await ask_one(model, "Fill in the form.", "Say hello", 500, form=form)
            print(f"works    {model}  {reply}")
        except LLMError as error:
            print(f"PROBLEM  {model}  {error}")


if __name__ == "__main__":
    asyncio.run(main())
