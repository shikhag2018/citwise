"""Understand the question before we search. Plain rules, no AI."""

import re

# The search model doesn't know these short forms, so we write them out.
SHORT_FORMS = {
    "SCA": "strong customer authentication",
    "KYC": "customer due diligence, know your customer",
    "CDD": "customer due diligence",
    "AML": "anti-money laundering",
    "PSP": "payment service provider",
    "TPP": "third party payment service provider",
    "AISP": "account information service provider",
    "PISP": "payment initiation service provider",
    "CET1": "Common Equity Tier 1 capital",
    "TLPT": "threat-led penetration testing",
}

# "What is PSD2?", "explain the AI Act" -> the part after the opening words.
ASKS_ABOUT = re.compile(
    r"^\s*(?:what is|what's|whats|explain|define|describe|tell me about)"
    r"\s+(?:the\s+)?(.+?)[\s?.!]*$",
    re.IGNORECASE,
)


def write_out_short_forms(question: str) -> str:
    """ "How to do SCA" -> "How to do strong customer authentication"."""
    for short, full in SHORT_FORMS.items():
        # "strong SCA" becomes "strong customer authentication", not "strong strong ..."
        first_word = full.split()[0]
        question = re.sub(rf"\b(?:{first_word} )?{short}\b", full, question, flags=re.IGNORECASE)
    return question


def simplify(name: str) -> str:
    """ "AI-ACT" and "AI Act" both become "aiact", so we can compare them."""
    return re.sub(r"[^a-z0-9]", "", name.lower())


def find_law(question: str, laws: list[tuple[int, str, str]]) -> int | None:
    """If the question only asks what a law is, return that law's id.

    laws = (id, short name, title), e.g. (7, "PSD2", "Payment Services Directive 2")
    """
    match = ASKS_ABOUT.match(question)
    if not match:
        return None
    wanted = simplify(match[1])
    for law_id, short_name, title in laws:
        if wanted in (simplify(short_name), simplify(title)):
            return law_id
    return None
