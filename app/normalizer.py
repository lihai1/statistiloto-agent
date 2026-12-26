"""Semantic normalizer — converts raw user message into a tier-agnostic NormalizedRequest.

Design goals:
  - Language detection from message content (Hebrew chars → 'he', else 'en').
  - request_kind classification independent of tier.
  - Entity extraction for lottery operations, admin operations, and trivial requests.
  - confidence measures semantic interpretation certainty ONLY (not arg completeness).
  - param_provenance tracks where each extracted value came from.
  - Follow-up detection with conservative state inheritance (Phase 6).
  - Does NOT store execution_ready — that is computed by ToolResolver.

The normalizer is intentionally stateless except for the optional ConversationState.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

from app.tools.lottery_grpc import _STRENGTH_MAP

# ── Language detection ───────────────────────────────────────
HEBREW_RE = re.compile(r"[\u0590-\u05FF]")

# ── Request-kind classification regexes ─────────────────────
GREETING_RE = re.compile(
    r"\b(hi|hello|hey|greetings|good (morning|evening|afternoon)|what'?s? up|שלום|היי|הי|בוקר טוב|ערב טוב)\b",
    re.IGNORECASE,
)
GOODBYE_RE = re.compile(r"\b(bye|goodbye|thank|thanks|תודה|להתראות)\b", re.IGNORECASE)
CAPABILITIES_RE = re.compile(
    r"\b(what can you do|what are you able to do|what can i ask|help me|capabilities|\?+)\b",
    re.IGNORECASE,
)
HEBREW_CAPABILITIES_RE = re.compile(
    r"(מה אתה יכול|מה אתה יודע|איך אתה יכול לעזור|עזור לי|מה יש לך)",
    re.IGNORECASE,
)
OUT_OF_SCOPE_RE = re.compile(
    r"\b(weather|joke|news|stock|stocks|crypto|bitcoin|politics|sports|football)\b",
    re.IGNORECASE,
)
HEBREW_OUT_OF_SCOPE_RE = re.compile(
    r"(מזג האוויר|בדיחה|חדשות|מניות|ביטקוין|פוליטיקה|ספורט|כדורגל)",
    re.IGNORECASE,
)

# ── Lottery operation keyword regexes ────────────────────────
STATISTICS_KEYWORDS = re.compile(
    r"\b(hot|cold|warm|statistics|stats|frequent|frequency|most|least|pairs|triples|quads|quints|singles|numbers)\b",
    re.IGNORECASE,
)
HEBREW_STATISTICS_KEYWORDS = re.compile(
    r"(חמים|חמות|קרים|קרות|קר|חם|סטטיסטיקה|סטטיסטיקות|שכיחות|הופעות|זוגות|שלשות|רביעיות|חמישיות|שישיות|מספרים)",
    re.IGNORECASE,
)
FORM_GENERATION_RE = re.compile(
    r"\b(generate(?!d)|create|make).{0,30}(form|forms|combination|ticket|lucky)\b",
    re.IGNORECASE,
)
HEBREW_FORM_GENERATION_RE = re.compile(
    r"(?:צור|צרי|תיצור|תיצרי|תייצר|תייצרי|יצירת|הגרל(?!ת)|תגריל|תגרילי|יגריל).{0,30}(?:טופס|טפסים|מזל|צירוף|שילוב)",
    re.IGNORECASE,
)
# Bare generation verb with no object ("generate", "צור") — the user clearly
# wants form generation but gave no count → form_generation, resolver will
# produce a "how many forms" clarification instead of falling to the LLM.
BARE_GENERATE_RE = re.compile(
    r"^\s*(generate|create|make)\s*[.?!]*\s*$", re.IGNORECASE
)
HEBREW_BARE_GENERATE_RE = re.compile(
    r"^\s*(צור|צרי|תיצור|תייצר|תיצרי|תייצרי)\s*[.?!]*\s*$"
)
ANALYZE_RE = re.compile(
    r"\b(analyz(?:e|ed|ing|es)|analyse|analysis|what stands out|check|historical coverage|best historical|which has the best)\b",
    re.IGNORECASE,
)
HEBREW_ANALYZE_RE = re.compile(
    r"(נ.?תח|ניתוח|מה בולט|בדוק|האלה|האלו|כיסוי היסטורי|הכיסוי ההיסטורי|חוזקות|חולשות)",
    re.IGNORECASE,
)
SIMULATE_RE = re.compile(
    r"\b(simulat(?:e|ed|ing|es)|backtest|test my numbers|how (?:would|did) my numbers (?:have )?(?:do|done|perform))\b",
    re.IGNORECASE,
)
# Reporting a COMPLETED simulation ("I simulated...", "my simulation results")
# is not a request to run one — the user wants analysis of what happened.
SIM_REPORT_RE = re.compile(
    r"\b(?:i|we)\s+(?:just\s+|already\s+|have\s+|had\s+)?simulat(?:ed|ion)\b|"
    r"\bmy simulation\b|\bsimulation results?\b",
    re.IGNORECASE,
)
HEBREW_SIM_REPORT_RE = re.compile(r"סימלצתי|הסימולציה שלי")
HEBREW_SIMULATE_RE = re.compile(
    r"(דמה|סימולציה|סימלציה|בחן|בדיקת נתונים|איך המספרים שלי היו|איך היו המספרים שלי)",
    re.IGNORECASE,
)

# The newest draw itself ("what was the last draw?"). Plurals ("the last 10
# draws") are an archive range, not one draw.
LATEST_DRAW_RE = re.compile(
    r"\b(?:last|latest|most recent|newest)\s+(?:(?:lotto|lottery)\s+)?draw(?:ing)?\b|"
    r"\b(?:last|latest|most recent|newest)\s+(?:(?:lotto|lottery|draw|winning)\s+)+(?:results?|numbers)\b",
    re.IGNORECASE,
)
HEBREW_LATEST_DRAW_RE = re.compile(
    r"הגרלה\s+(?:של\s+)?(?:ה?לוטו\s+)?(?:ה?כי\s+)?ה?אחרונה|הגרלת\s+ה?לוטו\s+ה?אחרונה|"
    r"תוצאות\s+(?:של\s+)?(?:ה?לוטו|ה?הגרלה|ה?הגרלות)\s+ה?אחרונות"
)
# A statistics question may mention the last draw only as a point in time
# ("hot numbers since the last draw").
_STATISTICS_WORDS_RE = re.compile(
    r"\b(?:hot|cold|warm|statistics|stats|frequent|frequency|pairs|triples|quads|quints)\b|"
    r"חמים|חמות|קרים|קרות|סטטיסטי|שכיח|זוגות|שלשות|רביעיות|חמישיות|שישיות",
    re.IGNORECASE,
)


def _asks_latest_draw(message: str) -> bool:
    """True when the message asks what the newest draw was."""
    return bool(
        (LATEST_DRAW_RE.search(message) or HEBREW_LATEST_DRAW_RE.search(message))
        and not _STATISTICS_WORDS_RE.search(message)
    )


# ── Admin operation keyword regexes ──────────────────────────
# A save request: a save verb with what to save. "save" alone also takes a
# reference to a shown result ("the first pair", "these", "it") or bare numbers.
ADMIN_SAVE_RE = re.compile(
    r"\b(save|keep|store)s?\b.{0,50}(numbers?|form|combination)\b|"
    r"\bsave\b.{0,50}\b(forms|combinations|pairs?|triples?|triplets?|trios?|quads?|quints?|groups?|sets?|these|those|them|it|this|that|one)\b|"
    r"^\s*(?:please\s+)?save\b[^.?!\n]{0,30}?\b\d{1,2}\b",
    re.IGNORECASE,
)
LIST_SAVED_RE = re.compile(
    r"\b(list|show|view|display|see)\b.{0,40}\b(saved|bookmarked)\b.{0,20}\bnumbers?\b|"
    r"\bsaved numbers\b",
    re.IGNORECASE,
)
HEBREW_LIST_SAVED_RE = re.compile(
    r"(מספרים\s*שמורים|השמורים\s*שלי|שמורים\s*שלי|רשימת\s*מספרים|המספרים\s*של\s*הארנק)",
)
_HE_SAVE_VERB = r"(?<![א-ת])(?:שמור|שמרי|תשמור|תשמרי|לשמור)(?![א-ת])"
HEBREW_ADMIN_SAVE_RE = re.compile(
    r"(שמור|שמרי|תשמור|תשמרי|שמירת|שמירה).{0,50}(מספרים|טופס|צירוף)|"
    + _HE_SAVE_VERB + r".{0,50}(מספרי|טפסים|צירופים|זוגות|שלשות|שלישיות|רביעיות|חמישיות|קבוצות|זוג|שלשה|שלישיי?ה|רביעיי?ה|חמישיי?ה|קבוצה|אלה|אלו|אותם|אותן|אותו|אותה|זה|זאת)(?![א-ת])|"
    + _HE_SAVE_VERB + r"[^.?!\n]{0,30}?(?<!\d)\d{1,2}(?!\d)",
    re.IGNORECASE,
)
ADMIN_AUDIT_RE = re.compile(
    r"\b(audit|log|history|token usage|usage)\b",
    re.IGNORECASE,
)
HEBREW_ADMIN_AUDIT_RE = re.compile(
    r"(יומן|יומני|ביקורת|אבטחה|שימוש|טוקנים)",
    re.IGNORECASE,
)
ADMIN_CODE_RE = re.compile(
    r"\b(read (?:code|file)|edit(?:\s+(?:file|code))?|list files|list db tables|query db|"
    r"search (?:the )?(?:web|internet|online)|scraper)\b",
    re.IGNORECASE,
)
HEBREW_ADMIN_CODE_RE = re.compile(
    r"(קרא (?:קוד|קובץ)|ערוך(?:\s+(?:קובץ|קוד))?|רשימת קבצים|רשימת טבלאות|שאילתת db|חפש באינטרנט|חיפוש ברשת|סקרייפר)",
    re.IGNORECASE,
)

# ── Group-size detection (language-agnostic) ─────────────────
GROUP_SIZE_PATTERNS = [
    # Hebrew words
    ("he", re.compile(r"מספרים|מספר(?:\s|$)", re.IGNORECASE), 1),
    ("he", re.compile(r"זוגות|זוג(?:\s|$)", re.IGNORECASE), 2),
    ("he", re.compile(r"שלשות|שלישיות|שלשה|שלישית", re.IGNORECASE), 3),
    ("he", re.compile(r"רביעיות|רביעייה|רביעי", re.IGNORECASE), 4),
    ("he", re.compile(r"חמישיות|חמישייה|חמישי", re.IGNORECASE), 5),
    ("he", re.compile(r"שישיות|שישייה|שישי|שש(?:\s|$)", re.IGNORECASE), 6),
    # English words
    ("en", re.compile(r"\bsingles?\b|\bnumbers?\b(?!\s+pairs)", re.IGNORECASE), 1),
    ("en", re.compile(r"\bpairs?\b|\bdoub(?:le|les)?\b", re.IGNORECASE), 2),
    ("en", re.compile(r"\btriples?\b|\btriplets?\b|\bthrees?\b", re.IGNORECASE), 3),
    ("en", re.compile(r"\bquads?\b|\bquadruples?\b|\bfours?\b", re.IGNORECASE), 4),
    ("en", re.compile(r"\bquints?\b|\bquintuples?\b|\bfives?\b", re.IGNORECASE), 5),
    ("en", re.compile(r"\bsix(?:es|es|s)?\b|\bsix-number\b|\bfull combination", re.IGNORECASE), 6),
]

# ── Strength detection ───────────────────────────────────────
STRENGTH_HOT_RE = re.compile(r"\b(hot|warm|most frequent|highest|strong)\b", re.IGNORECASE)
STRENGTH_COLD_RE = re.compile(r"\b(cold|least frequent|lowest|weak)\b", re.IGNORECASE)
HEBREW_STRENGTH_HOT_RE = re.compile(r"חמים|חמות|חם|נפוצים|הכי שכיח", re.IGNORECASE)
HEBREW_STRENGTH_COLD_RE = re.compile(r"קרים|קרות|קר|הכי פחות", re.IGNORECASE)

# ── Number extraction ────────────────────────────────────────
NUMBER_RE = re.compile(r"\b(\d{1,2})\b")

# ── How many / top N ─────────────────────────────────────────
HOW_MANY_RE = re.compile(r"(?:top|show|give|get|first|generate|create|make)\s+(\d+)", re.IGNORECASE)
HEBREW_HOW_MANY_RE = re.compile(r"(?:ה\s*\d+|\d+)\s+(ראשונים|ראשונות|ראשון|ראשונה)", re.IGNORECASE)

# ── File path extraction ─────────────────────────────────────
FILE_PATH_RE = re.compile(r"\b([\w\-/.]+\.(?:py|yaml|yml|json|md|txt|java|go|ts|js|proto|sql))\b")


@dataclass
class ConversationState:
    """Conservative conversation-state for follow-up detection.

    Tracks the last NormalizedRequest so follow-ups can inherit compatible
    parameters. State is only used when a follow-up indicator is present.

    Clarification answers: when the last request had a `missing_hint` (the agent
    asked a clarification question), a short reply is treated as a follow-up
    answer even without conversational markers like "and" / "also".
    """
    last_request: Optional["NormalizedRequest"] = None
    # Number results shown earlier in the conversation (see app.save_origin).
    recent_results: list = field(default_factory=list)

    def is_followup(self, message: str) -> bool:
        """Detect follow-up indicators in the message.

        A message is a follow-up if:
        1. It starts with or contains a conversational marker (and, also, גם, ...), OR
        2. The last request had a missing_hint and the reply is short (≤ 6 words)
           — this is a clarification answer.
        """
        msg = message.strip()
        if _asks_latest_draw(msg):
            # Complete on its own, so never an answer to an earlier question.
            return False
        followup_markers = [
            "and ", "also ", "what about ", "how about ", "and the ",
            "ו", "גם ", "מה לגבי ", "מה עם ", "ו",
        ]
        has_marker = any(
            msg.lower().startswith(m.strip()) or (" " + m.strip()) in msg.lower()
            for m in followup_markers
        ) or msg.lower() in {"and?", "?", "what about?", "and them?"}

        if has_marker:
            return True

        # Clarification answer: last request asked a question, reply is short.
        last = self.last_request
        if last and last.missing_hint and last.operation == "save_numbers":
            # Only numbers or a position ("2", "the second") answer a save
            # question; a new request or "thanks" is not swallowed as one.
            return _answers_save_question(msg)
        if last and last.missing_hint:
            word_count = len(msg.split())
            if word_count <= 6:
                return True

        return False

    def compatible_params(self, current: "NormalizedRequest") -> dict:
        """Return compatible parameters from last_request that can be inherited.

        Normal case: only inherit when request kinds are compatible (e.g.
        statistics→statistics). Do not inherit across incompatible kinds.

        Clarification answer: when the last request had a missing_hint, the
        current message is answering the clarification, not starting a new
        request. In this case, inherit request_kind and operation from the
        last request, plus any previously-extracted params that are still
        missing in current.
        """
        last = self.last_request
        if not last:
            return {}

        # Clarification answer path: last request had a missing_hint.
        if last.missing_hint:
            compat: dict = {}
            # Inherit request_kind and operation so the tool resolver can
            # complete execution with the newly provided value.
            compat["request_kind"] = last.request_kind
            compat["operation"] = last.operation
            # Inherit previously-extracted params that are still missing.
            for field in ["group_size", "strength", "numbers", "how_many", "archive_window", "simulate_window", "file_path", "category"]:
                current_val = getattr(current, field)
                last_val = getattr(last, field)
                if current_val is None and last_val is not None:
                    compat[field] = last_val
            return compat

        # Normal follow-up path: only inherit if kinds match.
        if current.request_kind != last.request_kind:
            return {}
        compat = {}
        for field in ["group_size", "strength", "numbers", "how_many", "archive_window", "simulate_window", "file_path"]:
            current_val = getattr(current, field)
            last_val = getattr(last, field)
            if current_val is None and last_val is not None:
                compat[field] = last_val
        return compat


@dataclass
class NormalizedRequest:
    """Tier-agnostic semantic interpretation of the user request."""

    language: str = "en"                    # detected from message content
    request_kind: str = "out_of_scope"      # see REQUEST_KINDS
    operation: Optional[str] = None         # resolved tool/operation name (if any)
    group_size: Optional[int] = None        # 1-6
    strength: Optional[str] = None          # "hot" | "cold" | int
    numbers: Optional[list[int]] = None     # for analyze / save_numbers
    how_many: Optional[int] = None          # for get_statistics / generate_form
    archive_window: Optional[dict] = None   # {window_from, window_to}
    simulate_window: Optional[dict] = None  # {window_from, window_to} for simulate
    file_path: Optional[str] = None         # for read_code / edit_file / list_files
    sql: Optional[str] = None               # for query_db
    content: Optional[str] = None           # for edit_file content
    old_string: Optional[str] = None        # for edit_file patch
    new_string: Optional[str] = None        # for edit_file patch
    category: Optional[str] = None          # for save_numbers (a key of app.save_origin)
    will_be: Optional[list[int]] = None     # for save_numbers: a form's strong number
    save_ref: Optional[dict] = None         # for save_numbers: the reference the agent asked about
    confidence: float = 0.0                 # semantic interpretation certainty [0,1]
    trivial_kind: Optional[str] = None      # "greeting" | "capabilities" | "goodbye"
    is_followup: bool = False               # follow-up indicator present?
    param_provenance: dict = field(default_factory=dict)  # field -> source
    client_intent_hint: Optional[str] = None  # untrusted client-provided intent
    missing_hint: Optional[str] = None      # predefined clarification text
    raw_message: str = ""                   # original message

    # Backwards compatibility: whether this request is a tool or a domain explanation
    requires_llm: bool = False              # true if a planner fallback is needed


# Valid request kinds
REQUEST_KINDS = {
    "trivial",
    "domain_explanation",
    "statistics",
    "number_analysis",
    "form_generation",
    "simulation",
    "latest_draw",
    "admin_operation",
    "out_of_scope",
    "ambiguous",
}


def _detect_language(message: str) -> str:
    """Detect language from message content. Hebrew chars → 'he', else 'en'."""
    if HEBREW_RE.search(message):
        return "he"
    return "en"


# A message is "language-neutral" when it contains no Hebrew characters AND no
# Latin letters — i.e. only digits, whitespace, and punctuation. Such messages
# (e.g. a bare "1" answering a clarification) carry no language signal, so the
# normalizer may inherit the language from the prior conversation turn instead.
LATIN_LETTER_RE = re.compile(r"[a-zA-Z]")


def _is_language_neutral(message: str) -> bool:
    """Return True when the message contains only digits/whitespace/punctuation.

    A language-neutral message has neither Hebrew characters nor Latin letters,
    so content-based language detection is meaningless. In that case the caller
    may fall back to the conversation's last-request language.
    """
    if not message:
        return True
    if HEBREW_RE.search(message):
        return False
    if LATIN_LETTER_RE.search(message):
        return False
    return True


def _extract_numbers(message: str) -> list[int]:
    """Extract all 1-2 digit numbers from the message."""
    return [int(n) for n in NUMBER_RE.findall(message) if 1 <= int(n) <= 99]


def _extract_group_size(message: str, lang: str) -> Optional[int]:
    """Extract group size from explicit keywords (1-6)."""
    for l, pattern, size in GROUP_SIZE_PATTERNS:
        if l == lang and pattern.search(message):
            return size
    return None


def _extract_strength(message: str, lang: str) -> Optional[str]:
    """Extract hot/cold preference from the message."""
    if lang == "he":
        if HEBREW_STRENGTH_HOT_RE.search(message):
            return "hot"
        if HEBREW_STRENGTH_COLD_RE.search(message):
            return "cold"
    else:
        if STRENGTH_HOT_RE.search(message):
            return "hot"
        if STRENGTH_COLD_RE.search(message):
            return "cold"
    return None


def _extract_how_many(message: str, lang: str) -> Optional[int]:
    """Extract 'how many' / 'top N' from the message."""
    m = HOW_MANY_RE.search(message)
    if m:
        return int(m.group(1))
    if lang == "he":
        # "3 הראשונים" / "ה-3 הראשונים"
        m = HEBREW_HOW_MANY_RE.search(message)
        if m:
            return int(re.search(r"\d+", m.group(0)).group(0))
        # "3 טפסים" / "צור 3" — count adjacent to a form noun or generate verb
        m = re.search(r"(\d+)\s*(?:טופס|טפסים|צירוף|צירופים|שילוב|שילובים)", message)
        if not m:
            m = re.search(r"(?:צור|צרי|תיצור|תייצר|תיצרי|תייצרי|הגרל|תגריל|יגריל)\s*(\d+)", message)
        if m:
            return int(m.group(1))
    return None


def _extract_file_path(message: str) -> Optional[str]:
    """Extract a file path from the message."""
    m = FILE_PATH_RE.search(message)
    return m.group(1) if m else None


def _extract_archive_window(message: str, context: Optional[dict]) -> Optional[dict]:
    """Extract archive window from message or context."""
    # TODO: support explicit date ranges in message text
    # For now, use the context if it contains archive/window keys.
    if context:
        window = {}
        for k, v in context.items():
            if k in ("window_from", "window_to"):
                window[k] = v
        return window if window else None
    return None


def _classify_request_kind(message: str, lang: str) -> tuple[str, Optional[str]]:
    """Classify the request into a tier-agnostic request_kind.

    Returns (request_kind, trivial_kind).
    """
    msg = message.strip()

    # 1. Trivial / small talk
    if GREETING_RE.search(message) or msg.lower() in {"hi", "hello", "שלום", "היי", "הי"}:
        return "trivial", "greeting"
    if GOODBYE_RE.search(message):
        return "trivial", "goodbye"
    if CAPABILITIES_RE.search(message) or HEBREW_CAPABILITIES_RE.search(message):
        return "trivial", "capabilities"

    # 2. Admin operations — checked BEFORE out-of-scope so admin phrases
    # containing generic keywords win (e.g. "search the web for ... news"
    # must reach search_web, not be rejected because of "news").
    if LIST_SAVED_RE.search(message) or HEBREW_LIST_SAVED_RE.search(message):
        return "admin_operation", None
    if ADMIN_SAVE_RE.search(message) or HEBREW_ADMIN_SAVE_RE.search(message):
        return "admin_operation", None
    if ADMIN_AUDIT_RE.search(message) or HEBREW_ADMIN_AUDIT_RE.search(message):
        return "admin_operation", None
    if ADMIN_CODE_RE.search(message) or HEBREW_ADMIN_CODE_RE.search(message):
        return "admin_operation", None

    # 3. Out of scope (deterministic)
    if OUT_OF_SCOPE_RE.search(message) or HEBREW_OUT_OF_SCOPE_RE.search(message):
        return "out_of_scope", None

    # 4. Form generation
    if FORM_GENERATION_RE.search(message) or HEBREW_FORM_GENERATION_RE.search(message):
        return "form_generation", None
    if BARE_GENERATE_RE.search(message) or HEBREW_BARE_GENERATE_RE.search(message):
        return "form_generation", None

    # 5. Simulation / backtest
    if SIMULATE_RE.search(message) or HEBREW_SIMULATE_RE.search(message):
        # Past-tense reporting of a finished simulation is analysis, not a request.
        if SIM_REPORT_RE.search(message) or HEBREW_SIM_REPORT_RE.search(message):
            return "ambiguous", None
        return "simulation", None

    # 6. Number analysis
    if ANALYZE_RE.search(message) or HEBREW_ANALYZE_RE.search(message):
        return "number_analysis", None

    # 7. The newest draw. Before statistics, which "numbers" would also match.
    if _asks_latest_draw(message):
        return "latest_draw", None

    # 8. Statistics
    if STATISTICS_KEYWORDS.search(message) or HEBREW_STATISTICS_KEYWORDS.search(message):
        return "statistics", None

    # 9. Domain explanation (what is X)
    # Note: מהם removed — it ambiguously matches "איזה מהם" (which of them),
    # causing analyze-style prompts to be misclassified as domain_explanation.
    if re.search(r"\b(what is|what are|explain|how does|what does|מה זה|מה זאת|מהי)\b", message, re.IGNORECASE):
        return "domain_explanation", None

    # 10. Ambiguous
    if "?" in message or len(message.split()) < 4:
        return "ambiguous", None

    return "out_of_scope", None


def _resolve_operation(request_kind: str) -> Optional[str]:
    """Map request kind to the most likely operation name (preliminary).

    Operation names align with app.tool_resolver.OPERATION_SPECS keys.
    """
    mapping = {
        "statistics": "group_frequency",
        "number_analysis": "analyze_numbers",
        "form_generation": "generate_form",
        "simulation": "simulate_numbers",
        "latest_draw": "latest_draw",
        "admin_operation": None,  # determined by further admin keyword matching
    }
    return mapping.get(request_kind)


def _resolve_admin_operation(message: str, lang: str, file_path: Optional[str] = None) -> Optional[str]:
    """Determine the specific admin operation from the message.""

    Args:
        message: raw user message.
        lang: detected language.
        file_path: extracted file path, if any.
    """
    if LIST_SAVED_RE.search(message) or HEBREW_LIST_SAVED_RE.search(message):
        return "list_saved_numbers"
    if ADMIN_SAVE_RE.search(message) or HEBREW_ADMIN_SAVE_RE.search(message):
        return "save_numbers"
    if re.search(r"\b(audit log|audit)\b", message, re.IGNORECASE) or \
       re.search(r"(יומן הפעולות|יומן)", message, re.IGNORECASE):
        return "query_audit_log"
    if re.search(r"\b(token usage|usage)\b", message, re.IGNORECASE) or \
       re.search(r"(שימוש טוקנים|טוקנים|שימוש)", message, re.IGNORECASE):
        return "read_token_usage"
    if re.search(r"\b(scraper)\b", message, re.IGNORECASE) or \
       re.search(r"(סקרייפר|סרוק|לסרוק)", message, re.IGNORECASE):
        return "trigger_scraper"
    if re.search(r"\bsearch (?:the )?(?:web|internet|online)\b", message, re.IGNORECASE) or \
       re.search(r"(חפש באינטרנט|חיפוש ברשת)", message, re.IGNORECASE):
        return "search_web"
    if re.search(r"\bread (?:code|file)\b", message, re.IGNORECASE) or \
       re.search(r"(קרא קוד|קרא קובץ)", message, re.IGNORECASE):
        return "read_code"
    if re.search(r"\bedit (?:file|code)\b", message, re.IGNORECASE) or \
       re.search(r"(ערוך קובץ|ערוך קוד)", message, re.IGNORECASE):
        return "edit_file"
    if re.search(r"\blist files\b", message, re.IGNORECASE) or \
       re.search(r"(רשימת קבצים|הצג קבצים)", message, re.IGNORECASE):
        return "list_files"
    if re.search(r"\blist db tables\b", message, re.IGNORECASE) or \
       re.search(r"(רשימת טבלאות|הצג טבלאות)", message, re.IGNORECASE):
        return "list_db_tables"
    if re.search(r"\bquery db\b", message, re.IGNORECASE) or \
       re.search(r"(שאילתת db|שאילתת מסד)", message, re.IGNORECASE):
        return "query_db"

    # Fallback: if a file path is present and the user said edit/read, resolve.
    if file_path and (re.search(r"\b(edit|change)\b", message, re.IGNORECASE) or \
                     re.search(r"(ערוך|שנה|החלף)", message, re.IGNORECASE)):
        return "edit_file"
    if file_path and (re.search(r"\b(read|show)\b", message, re.IGNORECASE) or \
                     re.search(r"(קרא|הצג)", message, re.IGNORECASE)):
        return "read_code"
    return None


def _compute_confidence(request_kind: str, message: str, has_required: bool) -> float:
    """Compute semantic interpretation confidence (NOT argument completeness)."""
    if request_kind == "trivial":
        return 1.0
    if request_kind == "out_of_scope" and len(message.strip()) > 0:
        return 1.0
    if request_kind in ("statistics", "number_analysis", "form_generation", "simulation", "latest_draw", "admin_operation"):
        # Confidence is high if we identified the operation intent clearly.
        # Missing required parameters does NOT lower confidence.
        return 0.9 if has_required else 0.85
    if request_kind == "domain_explanation":
        return 0.9
    if request_kind == "ambiguous":
        return 0.4
    return 0.7


def _predefined_clarification(request_kind: str, operation: Optional[str], language: str) -> Optional[str]:
    """Return a deterministic missing-parameter clarification if known."""
    if request_kind == "statistics" and operation == "group_frequency":
        if language == "he":
            return "באיזה גודל קבוצה תרצה לבדוק? לדוגמה: זוגות (2), שלשות (3), מספרים בודדים (1)."
        return "What group size would you like? E.g. pairs (2), triples (3), singles (1)."

    if request_kind == "admin_operation" and operation == "edit_file":
        if language == "he":
            return "מה התוכן או השינוי שתרצה לבצע בקובץ?"
        return "What content or change would you like to apply to the file?"

    if request_kind == "admin_operation" and operation == "query_db":
        if language == "he":
            return "מהי שאילתת ה-SQL שתרצה להריץ? (לקריאה בלבד)"
        return "What SQL query would you like to run? (read-only)"

    if request_kind == "form_generation" and operation == "generate_form":
        if language == "he":
            return "כמה טפסים תרצה ליצור?"
        return "How many forms would you like to generate?"

    if request_kind == "number_analysis" and operation == "analyze_numbers":
        if language == "he":
            return "אילו מספרים תרצה לנתח?"
        return "Which numbers would you like to analyze?"

    if request_kind == "simulation" and operation == "simulate_numbers":
        if language == "he":
            return "אילו מספרים תרצה לבחון? (6, 8, 10, או 12 מספרים)"
        return "Which numbers would you like to backtest? (6, 8, 10, or 12 numbers)"

    return None


def _extract_clarification_value(
    message: str,
    last_request: NormalizedRequest,
) -> dict:
    """Extract a clarification answer based on what was asked.

    When the last request had a missing_hint, the user's reply is an answer
    to that specific question. This helper extracts the value based on the
    operation and the missing parameter.

    Returns a dict of {field: value} for the extracted clarification value.
    """
    if not last_request or not last_request.missing_hint or not last_request.operation:
        return {}

    op = last_request.operation
    msg = message.strip()

    # generate_form: "how_many" was asked → bare number = how_many
    if op == "generate_form":
        m = re.match(r"^(\d+)$", msg)
        if m:
            return {"how_many": int(m.group(1))}
        # "10 forms" / "10 טפסים"
        m = re.search(r"(\d+)", msg)
        if m:
            return {"how_many": int(m.group(1))}

    # group_frequency: "group_size" was asked → bare number (1-6) or group keyword
    if op == "group_frequency":
        # Try group-size keywords first (handles "שלשות", "pairs", etc.)
        lang = last_request.language
        gs = _extract_group_size(msg, lang)
        if gs is not None:
            return {"group_size": gs}
        # Bare number 1-6
        m = re.match(r"^(\d)$", msg)
        if m and 1 <= int(m.group(1)) <= 6:
            return {"group_size": int(m.group(1))}

    # group_frequency: "strength" was asked → hot/cold
    if op == "group_frequency":
        lang = last_request.language
        strength = _extract_strength(msg, lang)
        if strength is not None:
            return {"strength": strength}

    # analyze_numbers: "form" (numbers) was asked → extract numbers
    if op == "analyze_numbers":
        nums = _extract_numbers(msg)
        if nums:
            return {"numbers": nums}

    # save_numbers: "numbers" was asked → extract numbers
    if op == "save_numbers":
        nums = _extract_numbers(msg)
        if nums:
            return {"numbers": nums}

    # simulate_numbers: "form" (numbers) was asked → extract numbers
    if op == "simulate_numbers":
        nums = _extract_numbers(msg)
        if nums:
            return {"numbers": nums}

    # search_web: "query" was asked → use the raw message as the query
    if op == "search_web":
        if msg:
            return {"raw_message": msg}

    return {}


def _apply_state_inheritance(
    request: NormalizedRequest,
    conversation: Optional[ConversationState],
) -> NormalizedRequest:
    """Conservatively inherit compatible parameters from conversation state.

    Clarification answers: when the last request had a missing_hint, the
    current message is treated as an answer. We:
    1. Extract the clarification value from the message.
    2. Inherit request_kind, operation, and previously-extracted params.
    3. Merge the clarification value into the request.
    4. Re-compute missing_hint and confidence based on the merged state.
    """
    if not conversation or not conversation.is_followup(request.raw_message):
        request.is_followup = False
        return request

    last = conversation.last_request
    if not last:
        request.is_followup = False
        return request

    request.is_followup = True

    # If this is a clarification answer, extract the value first.
    clarification_values: dict = {}
    if last.missing_hint:
        clarification_values = _extract_clarification_value(request.raw_message, last)

    compat = conversation.compatible_params(request)
    for field, value in compat.items():
        setattr(request, field, value)
        request.param_provenance[field] = "state"

    # Merge clarification values (these take priority over inherited values).
    for field, value in clarification_values.items():
        setattr(request, field, value)
        request.param_provenance[field] = "clarification"

    # Re-compute missing_hint and confidence if we inherited request_kind/operation.
    if last.missing_hint and ("request_kind" in compat or "operation" in compat):
        request.missing_hint = _predefined_clarification(request.request_kind, request.operation, request.language)
        has_required = request.operation is not None
        request.confidence = _compute_confidence(request.request_kind, request.raw_message, has_required)

    return request


def normalize(
    message: str,
    lang_hint: Optional[str] = None,
    context: Optional[dict] = None,
    conversation: Optional[ConversationState] = None,
    client_intent_hint: Optional[str] = None,
) -> NormalizedRequest:
    """Normalize a raw user message into a tier-agnostic NormalizedRequest.

    Args:
        message: raw user message text.
        lang_hint: optional client-provided language hint (not authoritative).
        context: structured UI context (page, groupSize, numbers, etc.).
        conversation: optional conversation state for follow-up detection.
        client_intent_hint: untrusted client-provided intent string.

    Returns:
        NormalizedRequest with language, request_kind, operation, entities,
        confidence, and provenance. execution_ready is intentionally NOT set.
    """
    language = _detect_language(message)
    # Client lang hint is kept only for backwards compatibility/filtering,
    # but content-derived language is authoritative.
    raw_message = message

    # Language-neutral messages (only digits/whitespace/punctuation, e.g. a
    # bare "1" answering a clarification) carry no language signal. Inherit the
    # language from the prior conversation turn when available so downstream
    # prompts/responses stay consistent with the ongoing conversation.
    language_inherited = False
    if _is_language_neutral(message) and conversation is not None and conversation.last_request is not None:
        language = conversation.last_request.language
        language_inherited = True

    request_kind, trivial_kind = _classify_request_kind(message, language)
    operation = _resolve_operation(request_kind)

    provenance: dict[str, str] = {
        "language": "conversation" if language_inherited else "message",
        "request_kind": "message",
    }

    # Extract common entities
    # Context numbers (from UI) are authoritative when present — message-extracted
    # numbers may include counts (e.g. "generated 3 forms") that aren't lottery numbers.
    context_numbers = context.get("numbers") if context else None
    if isinstance(context_numbers, list) and context_numbers:
        numbers = [int(n) for n in context_numbers if isinstance(n, (int, float)) and 1 <= int(n) <= 99]
        if numbers:
            provenance["numbers"] = "context"
        else:
            numbers = _extract_numbers(message)
            if numbers:
                provenance["numbers"] = "message"
    else:
        numbers = _extract_numbers(message)
        if numbers:
            provenance["numbers"] = "message"

    group_size = _extract_group_size(message, language)
    if group_size is not None:
        provenance["group_size"] = "message"
    elif context and context.get("groupSize") is not None:
        group_size = int(context["groupSize"]) if 1 <= int(context["groupSize"]) <= 6 else None
        if group_size is not None:
            provenance["group_size"] = "context"

    strength = _extract_strength(message, language)
    if strength is not None:
        provenance["strength"] = "message"
    elif context and context.get("ordering") in ("hot", "cold"):
        strength = context["ordering"]
        provenance["strength"] = "context"

    how_many = _extract_how_many(message, language)
    if how_many is not None:
        provenance["how_many"] = "message"
    elif context and context.get("howMany") is not None:
        how_many = int(context["howMany"])
        provenance["how_many"] = "context"

    archive_window = _extract_archive_window(message, context)
    if archive_window:
        provenance["archive_window"] = "context"

    # Simulate window (optional sub-range for backtest). Extracted from context
    # keys simulate_from/simulate_to when available.
    simulate_window = None
    if context:
        sim_w = {}
        for k, v in context.items():
            if k in ("simulate_from", "simulate_to"):
                sim_w["window_from" if k == "simulate_from" else "window_to"] = v
        if sim_w:
            simulate_window = sim_w
            provenance["simulate_window"] = "context"

    file_path = _extract_file_path(message)
    if file_path:
        provenance["file_path"] = "message"

    # Admin-specific operation refinement
    if request_kind == "admin_operation":
        admin_op = _resolve_admin_operation(message, language, file_path=file_path)
        if admin_op:
            operation = admin_op
            provenance["operation"] = "message"
    # The category of a save is set by _resolve_save, from where the numbers came.
    category = None

    # Compute confidence: clear operation identification with some entities.
    has_required = operation is not None
    confidence = _compute_confidence(request_kind, message, has_required)

    # Only set missing_hint when a required parameter is actually missing.
    # This prevents false follow-up detection when the request is complete.
    missing_hint = _predefined_clarification(request_kind, operation, language)
    if missing_hint:
        # Check if the operation's required params are all present.
        if operation == "group_frequency" and group_size is not None and strength is not None:
            missing_hint = None
        elif operation == "generate_form" and how_many is not None:
            missing_hint = None
        elif operation == "analyze_numbers" and numbers:
            missing_hint = None
        elif operation == "save_numbers" and numbers:
            missing_hint = None
        elif operation == "simulate_numbers" and numbers:
            missing_hint = None

    request = NormalizedRequest(
        language=language,
        request_kind=request_kind,
        operation=operation,
        group_size=group_size,
        strength=strength,
        numbers=numbers if numbers else None,
        how_many=how_many,
        archive_window=archive_window,
        simulate_window=simulate_window,
        file_path=file_path,
        category=category,
        confidence=confidence,
        trivial_kind=trivial_kind,
        is_followup=False,
        param_provenance=provenance,
        client_intent_hint=client_intent_hint,
        missing_hint=missing_hint,
        raw_message=raw_message,
        requires_llm=False,
    )

    # Apply conservative state inheritance
    request = _apply_state_inheritance(request, conversation)

    if request.operation == "save_numbers":
        _resolve_save(request, conversation)

    return request


def _resolve_save(request: NormalizedRequest, conversation: Optional[ConversationState]) -> None:
    """Settle what a save request saves and in which wallet category.

    The numbers are the ones in the message, or the shown result the message
    points at ("the second form", "the first pair", "these"). The category
    follows from where the numbers came from (app.save_origin); the user
    calling them lucky numbers wins. When several shown results fit and the
    user did not say which, the request asks instead of guessing.
    """
    from app import save_origin

    msg = request.raw_message
    recent = conversation.recent_results if conversation else []
    last = conversation.last_request if conversation else None
    pending = last.save_ref if (request.is_followup and last and last.operation == "save_numbers") else None
    request.save_ref = None
    request.will_be = None
    request.category = None
    # "pair", "hottest" or "form 2" name what to save here; they are not parameters.
    request.group_size = request.strength = request.how_many = None

    if FORM_GENERATION_RE.search(msg) or HEBREW_FORM_GENERATION_RE.search(msg):
        # "generate ... and save": the numbers do not exist yet.
        return

    numbers = request.numbers or []
    if len(numbers) == 1 and _COUNT_OF_NUMBERS_RE.search(msg):
        # "save me 5 numbers": a count, not a lottery number.
        numbers, request.numbers = [], None
    ref = save_origin.parse_reference(msg, pending)
    # A number next to "forms" or "pairs" counts or picks results; it is not a lottery number.
    points_at_result = ref is not None and (
        not numbers or ref["several"] or (len(numbers) == 1 and (ref["kind"] != "any" or pending))
    )
    if points_at_result:
        status, found = save_origin.resolve_reference(ref, recent)
        if status == "ok":
            request.numbers = found["numbers"]
            request.will_be = found["will_be"]
            request.category = found["category"]
            request.param_provenance["numbers"] = "reference"
            request.missing_hint = None
        else:
            request.numbers = None
            if status == "ask":
                request.save_ref = {"kind": ref["kind"], "size": ref["size"]}
                request.missing_hint = _which_one_hint(found, request.language)
            else:
                request.missing_hint = _SAVE_WHICH_NUMBERS[request.language == "he"]
    elif numbers:
        request.category, request.will_be = save_origin.origin_of(numbers, recent)
        request.missing_hint = None
    else:
        request.missing_hint = _SAVE_WHICH_NUMBERS[request.language == "he"]

    if request.numbers and any(not 1 <= n <= save_origin.MAX_NUMBER for n in request.numbers):
        # The server refuses these; say so before asking for approval.
        request.numbers = None
        request.missing_hint = _SAVE_OUT_OF_RANGE[request.language == "he"]

    if request.numbers and save_origin.is_explicit_lucky(msg):
        request.category, request.will_be = save_origin.LUCKY, None
    if request.category:
        request.param_provenance["category"] = "origin"


def _answers_save_question(message: str) -> bool:
    """True when a short reply answers "which numbers?" or "which one?"."""
    from app import save_origin

    if len(message.split()) > 6:
        return False
    kind, _ = _classify_request_kind(message, _detect_language(message))
    if kind in ("trivial", "form_generation", "simulation", "admin_operation", "domain_explanation"):
        return False
    ref = save_origin.parse_reference(message, {"kind": "any", "size": None})
    if ref is not None and ref.get("index") is not None:
        return True
    return bool(_extract_numbers(message)) and kind not in ("statistics", "number_analysis")


_COUNT_OF_NUMBERS_RE = re.compile(r"(?<!\d)\d{1,2}\s+(?:מספרים|numbers)(?![א-תa-z])", re.IGNORECASE)
_SAVE_OUT_OF_RANGE = (
    "Lotto numbers are between 1 and 37, so I can't save these. Which numbers would you like to save?",
    "מספרי הלוטו הם בין 1 ל-37, ולכן אי אפשר לשמור את המספרים האלה. אילו מספרים תרצה לשמור?",
)
_SAVE_WHICH_NUMBERS = ("Which numbers would you like to save?", "אילו מספרים תרצה לשמור?")


def _which_one_hint(count: int, language: str) -> str:
    if language == "he":
        return (f"אפשר לשמור סט אחד בכל בקשה, ובתשובה האחרונה יש {count} אפשרויות. "
                "איזו מהן לשמור? לדוגמה: השנייה, או 2.")
    return (f"I save one set per request, and the last answer has {count} options. "
            "Which one should I save? For example: the second, or 2.")
