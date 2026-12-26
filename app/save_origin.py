"""Where saved numbers came from: category keys, shown results, references.

The wallet has three categories. The agent never asks the LLM which one a
save belongs to: the category follows from where the numbers came from, which
the code knows from the number results it showed earlier in the conversation.

  - a form the chat generated            -> user-generated
  - a group from statistics or analysis  -> group-calculated
  - anything else (the user's own)       -> lucky
"""

from __future__ import annotations

import re
from typing import Optional

# The category keys of the wallet, as the server (SaveNumbersRequest.category)
# and ui-fable (NumbersCategory) know them. Defined here only.
LUCKY = "lucky"
USER_GENERATED = "user-generated"
GROUP_CALCULATED = "group-calculated"
CATEGORY_KEYS = (USER_GENERATED, GROUP_CALCULATED, LUCKY)

# Lotto numbers run from 1 to this; the server refuses a save outside it.
MAX_NUMBER = 37
# The strong number runs from 1 to this.
MAX_STRONG = 7

# How many shown number results a conversation remembers, and how many
# number groups of each.
MAX_RESULTS = 3
MAX_ITEMS = 60

_KIND_CATEGORY = {"forms": USER_GENERATED, "groups": GROUP_CALCULATED}

_HE = "א-ת"
_LUCKY_RE = re.compile(r"מספרי\s+ה?מזל|\blucky\b", re.IGNORECASE)

# Nouns that point at a shown result: (singular, plural, kind, group size).
def _noun(he_one: str, he_many: str, en_one: str, en_many: str) -> tuple[re.Pattern, re.Pattern]:
    return (re.compile(rf"(?<![{_HE}])ה?(?:{he_one})(?![{_HE}])|\b(?:{en_one})\b", re.IGNORECASE),
            re.compile(rf"(?<![{_HE}])ה?(?:{he_many})(?![{_HE}])|\b(?:{en_many})\b", re.IGNORECASE))


_NOUNS: list[tuple[re.Pattern, re.Pattern, str, Optional[int]]] = [
    (*_noun("טופס|צירוף", "טפסים|צירופים", "form|combination|ticket", "forms|combinations|tickets"), "forms", None),
    (*_noun("זוג", "זוגות", "pair", "pairs"), "groups", 2),
    (*_noun("שלשה|שלישייה|שלישיה", "שלשות|שלישיות", "triple|triplet|trio", "triples|triplets|trios"), "groups", 3),
    (*_noun("רביעייה|רביעיה", "רביעיות", "quad", "quads"), "groups", 4),
    (*_noun("חמישייה|חמישיה", "חמישיות", "quint", "quints"), "groups", 5),
    (*_noun("קבוצה", "קבוצות", "group|set", "groups|sets"), "groups", None),
]
_ANY_RE = re.compile(
    rf"(?<![{_HE}])(?:ה?אלה|ה?אלו|אותם|אותן|אותו|אותה|ה?זה|ה?זאת)(?![{_HE}])|\b(?:these|those|them|it|this|that|one)\b",
    re.IGNORECASE)

# Which one: (pattern, 0-based index; -1 is the last). Hebrew ordinals carry
# the definite article, so "שני טפסים" (two forms) is not "the second".
_ORDINALS: list[tuple[re.Pattern, int]] = [
    (re.compile(rf"(?<![{_HE}])ו?ה(?:ראשון|ראשונה)(?![{_HE}])|\b(?:first|1st)\b|ה?ח(?:ם|מה) ביותר|הכי ח(?:ם|מה)|ה?קרה? ביותר|הכי קרה?|\b(?:hottest|coldest|top)\b",
                re.IGNORECASE), 0),
    (re.compile(rf"(?<![{_HE}])ו?ה(?:שני|שנייה|שניה)(?![{_HE}])|\b(?:second|2nd)\b", re.IGNORECASE), 1),
    (re.compile(rf"(?<![{_HE}])ו?ה(?:שלישי|שלישית)(?![{_HE}])|\b(?:third|3rd)\b", re.IGNORECASE), 2),
    (re.compile(rf"(?<![{_HE}])ו?ה(?:רביעי|רביעית)(?![{_HE}])|\b(?:fourth|4th)\b", re.IGNORECASE), 3),
    (re.compile(rf"(?<![{_HE}])ו?ה(?:חמישי|חמישית)(?![{_HE}])|\b(?:fifth|5th)\b", re.IGNORECASE), 4),
    (re.compile(rf"(?<![{_HE}])ו?ה(?:אחרון|אחרונה)(?![{_HE}])|\blast\b", re.IGNORECASE), -1),
]

# "form 2" / "טופס מספר 2": the number is a position, not a lottery number.
_NOUN_NUMBER_RE = re.compile(
    r"(?:טופס|צירוף|זוג|שלשה|שלישייה|שלישיה|רביעייה|רביעיה|חמישייה|חמישיה|קבוצה|form|combination|ticket|pair|triple|triplet|trio|quad|quint|group|set)"
    r"\s*(?:מספר|number|no\.?|#)?\s*(\d{1,2})\b",
    re.IGNORECASE,
)
_BARE_NUMBER_RE = re.compile(r"^\s*(\d{1,2})\s*$")


def is_explicit_lucky(message: str) -> bool:
    """True when the user calls the numbers lucky numbers."""
    return bool(_LUCKY_RE.search(message or ""))


def result_entry(tool: str, result) -> Optional[dict]:
    """The number groups a tool result showed, or None when it showed none."""
    if not isinstance(result, dict) or "error" in result:
        return None
    if tool == "generate_form":
        kind = "forms"
        items = [{"numbers": f.get("numbers") or [], "strong": f.get("strong")}
                 for f in result.get("forms") or [] if isinstance(f, dict)]
    elif tool == "get_statistics":
        kind = "groups"
        items = [{"numbers": g.get("numbers") or []}
                 for g in result.get("groups") or [] if isinstance(g, dict)]
    elif tool == "analyze":
        kind = "groups"
        items = [{"numbers": e.get("numbers") or []}
                 for fg in result.get("frequency_groups") or [] if isinstance(fg, dict)
                 for e in fg.get("entries") or [] if isinstance(e, dict)]
    else:
        return None
    items = [i for i in items if i["numbers"]][:MAX_ITEMS]
    return {"kind": kind, "items": items} if items else None


def remember(recent: Optional[list], tool: str, result) -> list:
    """Return the remembered results with this tool result added (newest last)."""
    recent = list(recent or [])
    entry = result_entry(tool, result)
    if entry:
        recent.append(entry)
    return recent[-MAX_RESULTS:]


def origin_of(numbers: list[int], recent: Optional[list]) -> tuple[str, Optional[list[int]]]:
    """Category and strong number (as willBe) for numbers the user typed.

    Numbers equal to a form or group that was shown take that result's
    category; a form also keeps its strong number. Anything else is lucky.
    """
    wanted = sorted(numbers or [])
    for entry in reversed(recent or []):
        for item in entry.get("items", []):
            if sorted(item.get("numbers") or []) == wanted:
                return _KIND_CATEGORY[entry["kind"]], _will_be(item)
    return LUCKY, None


def _will_be(item: dict) -> Optional[list[int]]:
    strong = item.get("strong")
    return [strong] if isinstance(strong, int) and strong > 0 else None


def parse_reference(message: str, pending: Optional[dict] = None) -> Optional[dict]:
    """Read "the second form", "the first pair", "these", "it" from a message.

    Returns {"kind", "size", "index", "several"} or None. "several" is set
    when the message names more than one result ("the forms", "the first and
    the third"); one request saves one set, so that is asked about. `pending`
    is the reference the agent just asked about ("which one?"); a bare "2" or
    "the second" answers it.
    """
    msg = message or ""
    ref = None
    for one, many, kind, size in _NOUNS:
        several = bool(many.search(msg))
        if several or one.search(msg):
            ref = {"kind": kind, "size": size, "index": None, "several": several}
            break
    if ref is None and _ANY_RE.search(msg):
        ref = {"kind": "any", "size": None, "index": None, "several": False}
    positions = [idx for pattern, idx in _ORDINALS if pattern.search(msg)]
    index = positions[0] if positions else None
    if index is None:
        m = _NOUN_NUMBER_RE.search(msg) or (_BARE_NUMBER_RE.match(msg) if pending else None)
        if m:
            index = int(m.group(1)) - 1
    if ref is None or (pending and ref["kind"] == "any"):
        if not pending or index is None:
            return ref
        ref = {"kind": pending.get("kind", "any"), "size": pending.get("size"), "index": None, "several": False}
    ref["index"] = index
    ref["several"] = ref["several"] or len(positions) > 1
    return ref


def resolve_reference(ref: dict, recent: Optional[list]) -> tuple[str, object]:
    """Find what a reference points at in the remembered results.

    Returns ("ok", {"numbers", "will_be", "category"}), ("ask", count) when
    several fit and the user did not say which, or ("none", None).
    """
    for entry in reversed(recent or []):
        if ref["kind"] not in ("any", entry["kind"]):
            continue
        items = [i for i in entry["items"] if not ref.get("size") or len(i["numbers"]) == ref["size"]]
        if not items:
            continue
        index = ref.get("index")
        if ref.get("several") and len(items) > 1:
            return "ask", len(items)
        if index is None:
            if len(items) > 1:
                return "ask", len(items)
            index = 0
        if index >= len(items) or index < -1:
            return "ask", len(items)
        item = items[index]
        return "ok", {
            "numbers": list(item["numbers"]),
            "will_be": _will_be(item),
            "category": _KIND_CATEGORY[entry["kind"]],
        }
    return "none", None
