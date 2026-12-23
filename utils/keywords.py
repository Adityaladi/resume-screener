"""Job wording only. Never feed these substitutions into the trained classifier."""

import re

from spacy.lang.en.stop_words import STOP_WORDS

_SKILLS = {
    "machine learning": r"machine[\s-]+learning|ml",
    "SQL": r"sql|structured\s+query\s+language",
    "C++": r"c\+\+|cplusplus",
    "C#": r"c#|csharp|c\s+sharp",
    ".NET": r"\.net|dotnet",
    "Power BI": r"power\s*bi",
    "scikit-learn": r"scikit[\s-]*learn|sklearn",
}
_NAMES = tuple(_SKILLS)
_TOKEN = re.compile(
    r"(?<!\w)(?:"
    + "|".join(f"({pattern})" for pattern in _SKILLS.values())
    + r"|[a-z][\w]*)(?!\w)",
    re.IGNORECASE,
)


def terms(text: str) -> set[str]:
    text = re.sub(r"https?://\S+|www\.\S+|(?<!\S)\S+@\S+", " ", text.casefold())
    return {
        _NAMES[m.lastindex - 1] if m.lastindex else m.group()
        for m in _TOKEN.finditer(text)
        if m.lastindex or m.group() not in STOP_WORDS
    }


def keyword_gap(resume: str, job: str) -> tuple[list[str], list[str]]:
    offered, requested = terms(resume), terms(job)
    return (
        sorted(requested & offered, key=str.casefold),
        sorted(requested - offered, key=str.casefold),
    )
