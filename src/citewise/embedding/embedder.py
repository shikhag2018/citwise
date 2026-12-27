"""Turn text into vectors (lists of 384 numbers) with the bge-small model."""

import os
from functools import cache

from fastembed import TextEmbedding

MODEL_NAME = "BAAI/bge-small-en-v1.5"  # always name it: never rely on the default


@cache
def get_model() -> TextEmbedding:
    """Load the model once. @cache remembers it, so later calls reuse it.

    It may use about a third of the processor cores, so the computer stays cool
    and usable. Without a limit it takes as many as it can.
    """
    cores = os.process_cpu_count() or 1
    return TextEmbedding(model_name=MODEL_NAME, threads=max(1, cores // 3))


def embed_passages(texts: list[str]) -> list[list[float]]:
    """Vectors for chunks of the law (the things we search IN)."""
    vectors = get_model().passage_embed(texts)
    return [vector.tolist() for vector in vectors]


def embed_query(question: str) -> list[float]:
    """Vector for a user's question (the thing we search WITH)."""
    vectors = get_model().query_embed([question])
    return list(vectors)[0].tolist()


if __name__ == "__main__":
    vector = embed_passages(["Can a customer be identified by video call?"])[0]
    print(len(vector), vector[:5])