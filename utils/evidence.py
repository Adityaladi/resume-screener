"""Conservative English action and duration evidence on original lines."""

import re
from typing import NamedTuple


class Claim(NamedTuple):
    verb: str | None
    terms: set[str]
    years: int
    line: str
    start: int


HEAD = re.compile(
    r"^(?:requirements?|qualifications?|what you['’]ll need|must have|responsibilities|"
    r"required skills|essential skills|minimum qualifications|what you['’]ll do|in this role|you will):?$",
    re.IGNORECASE,
)
STOP = re.compile(
    r"^(?:benefits|perks|about us|preferred|nice to have|compensation)\b", re.IGNORECASE
)
BLOCK = re.compile(
    r"\b(?:no(?! downtime)|not|never|without|lack\w*|none|neither|unable|limited to|"
    r"plan\w*|hope\w*|want\w*|would|could|should|will|if|wish\w*|future|only observed|"
    r"learn\w*|aspir\w*|training|course\w*|tutorial\w*|studying|eager|interested|"
    r"colleague\w*|coworker\w*|teammate\w*|manager|team|they|he|she|others|"
    r"observed|watched|shadowed|assisted|helped|claimed|example|sample|"
    r"supervisor|designer|pasted|vacancy|job description|failed|avoided|declined|"
    r"cancelled|canceled|ago|denied|pretended|fictional|hypothetical|"
    r"required|seeking|responsible for|but|except|instead|unrelated|under|less than)\b|"
    r"n['’]t\b|[;!?]|[.]\s+\w",
    re.IGNORECASE,
)
YEARS = re.compile(r"\b(\d{1,2})\+?[\s-]*(?:years?|yrs?)\b", re.IGNORECASE)
ACTION = {
    "built": "build",
    "wrote": "write",
    "led": "lead",
    "ran": "run",
    "fit": "train",
    "trained": "train",
    "shipped": "build",
    "published": "create",
    "made": "make",
    "drove": "drive",
    "taught": "teach",
    "sold": "sell",
    "set": "set",
    "cut": "cut",
    "read": "read",
}
for verb in [
    "use",
    "debug",
    "develop",
    "create",
    "administer",
    "automate",
    "maintain",
    "tune",
    "prepare",
    "reconcile",
    "deploy",
    "manage",
    "package",
    "provision",
    "monitor",
    "audit",
    "design",
    "test",
    "implement",
    "configure",
    "migrate",
    "deliver",
    "support",
    "optimize",
    "operate",
    "analyze",
    "model",
    "process",
    "query",
    "perform",
    "conduct",
    "produce",
    "repair",
    "integrate",
    "install",
    "secure",
    "troubleshoot",
    "review",
    "coordinate",
    "execute",
    "track",
    "resolve",
    "validate",
    "inspect",
    "schedule",
    "negotiate",
    "forecast",
    "supervise",
    "oversee",
    "organize",
    "handle",
    "edit",
    "translate",
    "document",
    "evaluate",
    "improve",
    "update",
]:
    ACTION[verb + ("d" if verb.endswith("e") else "ed")] = verb
ACTION.update(debugged="debug", troubleshot="troubleshoot", oversaw="oversee")
ALIASES = {"classifiers": "models", "visualizations": "dashboards"}
IGNORE = {
    "a",
    "an",
    "the",
    "and",
    "of",
    "for",
    "to",
    "with",
    "by",
    "in",
    "on",
    "using",
    "via",
    "must",
    "have",
    "at",
    "least",
    "minimum",
    "required",
    "experience",
    "years",
    "year",
    "from",
}


def requirements(job: str) -> list[str]:
    # Run 4R line preservation, also accepting bullets and stopping at perks.
    units = [s.strip(" \t•*-") for s in job.splitlines() if s.strip()]
    start = next((i + 1 for i, s in enumerate(units) if HEAD.fullmatch(s)), 0)
    if (
        not start
        and len(units) > 1
        and not units[0].endswith(".")
        and all(s.endswith(".") for s in units[1:])
        and not YEARS.search(units[0])
    ):
        start = 1
    result = []
    for unit in units[start:]:
        if STOP.match(unit):
            break
        if unit and not HEAD.fullmatch(unit):
            result.append(unit)
        if len(result) == 12:
            break
    return result


def tokens(text: str) -> list[str]:
    text = re.sub(r"\bmachine[ -]learning\b", "ml", text.casefold())
    text = re.sub(r"\bpower\s+bi\b", "powerbi", text)
    text = re.sub(r"\bstructured query language\b", "sql", text)
    return re.findall(r"\.net\b|\w+(?:[.-]\w+)*(?:\+\+|#)?", YEARS.sub("", text))


def forms(word: str) -> set[str]:
    """Possible stems for regular past and gerund forms, including doubled finals."""
    roots = {word}
    for suffix in ("ed", "ing"):
        if word.endswith(suffix):
            stem = word[: -len(suffix)]
            roots.update([stem, stem + "e"])
            if len(stem) > 2 and stem[-1] == stem[-2]:
                roots.add(stem[:-1])
            if stem.endswith("i"):
                roots.add(stem[:-1] + "y")
    return roots


def claims(cv: str) -> tuple[list[Claim], set[str]]:
    candidates = []
    denied = set()
    for match in re.finditer(r"[^\r\n]+", cv):
        line = match.group().strip()
        if not line or len(line) > 400:
            continue
        text = line.lstrip("•*- \t")
        duration = YEARS.findall(text)
        if re.search(
            r"\b(?:never|not|no(?! downtime)|without|lack\w*)\b|n['’]t\b",
            text,
            re.IGNORECASE,
        ):
            denied.update(tokens(text))
        if (
            len(duration) > 1
            or (
                duration
                and (
                    "," in text
                    or re.search(
                        r"\b(?:up to|nearly|almost|about)\b", text, re.IGNORECASE
                    )
                )
            )
            or re.search(
                r"[:/]|[.-]\d+\s*years|\s+(?:and|rather than|instead of)\s+",
                text,
                re.IGNORECASE,
            )
            or BLOCK.search(re.sub("machine learning", "ML", text, flags=re.IGNORECASE))
        ):
            continue
        words = tokens(text)
        if words[:1] == ["i"]:
            words = words[1:]
        if not words:
            continue
        if words[0] == "spent" and duration:
            words = words[1:]
            if not words or not words[0].endswith("ing"):
                continue
            verb = words[0]
        else:
            verb = ACTION.get(words[0])
        if not verb and words[0].endswith("ed") and len(words[0]) > 4:
            verb = words[0]
        if not verb and not (duration and YEARS.match(text)):
            continue
        # Do not assign a duration or tool from a second activity to the first.
        if verb == "use":
            words = words[
                : next(
                    (i for i, w in enumerate(words) if w in {"to", "for", "on", "in"}),
                    len(words),
                )
            ]
        start = match.start() + match.group().index(line)
        candidates.append(
            Claim(
                verb,
                {ALIASES.get(w, w) for w in words},
                int(duration[0]) if duration else 0,
                line,
                start,
            )
        )
    return candidates, denied


def assess(req: str, candidates: list[Claim], denied: set[str]) -> dict:
    result = {
        "requirement": req,
        "status": "insufficient evidence",
        "evidence": None,
        "start": None,
        "end": None,
    }
    if len(req) > 400 or re.search(
        r"\b(?:or|not|no|months?)\b|[/;]|\d[.-]\d", req, re.IGNORECASE
    ):
        return result
    duration = YEARS.findall(req)
    words = [w for w in tokens(req) if w not in IGNORE]
    if not words or len(duration) > 1:
        return result
    action = None
    if not duration or words[0].endswith("ing") or words[0] in ACTION.values():
        action = words.pop(0)
    anchors = set(words)
    if not anchors or anchors <= denied:
        return result
    roots = forms(action) if action else set()
    best_years = -1
    for verb, terms, years, line, start in candidates:
        if not anchors <= terms or years <= best_years:
            continue
        if action and (not verb or not roots.intersection(forms(verb))):
            continue
        if not action and verb not in (None, "use"):
            continue
        if line.lstrip("-•* ").casefold().rstrip(".") == req.casefold().rstrip("."):
            continue
        if any(
            w in {"go", "r", "c", "rust", "swift", "excel", "react"}
            and not re.search(
                r"(?<!\w)" + re.escape(w.capitalize()) + r"(?![\w+#])",
                line,
            )
            for w in words
        ):
            continue
        best_years = years
        partial = bool(duration and years < int(duration[0]))
        result.update(
            status="partially evidenced" if partial else "evidenced",
            evidence=line,
            start=start,
            end=start + len(line),
        )
        if not partial:
            break
    return result


def analyze(cv: str, job: str) -> list[dict]:
    """Offsets are half-open character positions in the validated résumé text."""
    candidates, denied = claims(cv)
    return [assess(req, candidates, denied) for req in requirements(job)]
