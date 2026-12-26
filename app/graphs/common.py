"""Shared helpers for LangGraph worker subgraphs.

Centralizes patterns duplicated across nl_assistant, analyst, and admin_ops:
  - conversation history formatting
  - UI context formatting
  - document retrieval node factory
  - history append + truncation
  - HITL approval gate factory
"""

from __future__ import annotations

import json
import logging
from typing import Callable, Optional

from langgraph.types import interrupt, Command

from app.config.settings import get_tier_config
from app.llm.limiter import llm_invoke
from app.llm.router import get_llm
from app.rag.retriever import retrieve
from app.tools.registry import is_write_tool

log = logging.getLogger(__name__)

# Maximum messages retained in conversation history (10 user + 10 assistant exchanges).
HISTORY_CAP = 20


def emit_step(node: str) -> None:
    """Emit a step-started progress event to the stream writer.

    Nodes call this as their first statement so /chat/stream can relay a
    ``{"event": "progress", "node": <name>}`` event when the step *starts*
    (not after it completes, which is all stream_mode="updates" gives).
    No-op when the graph runs without a stream writer (plain invoke).
    """
    try:
        from langgraph.config import get_stream_writer
        get_stream_writer()({"event": "progress", "node": node})
    except Exception:
        pass


def message_text(resp) -> str:
    """Return an LLM reply as plain text.

    Ollama replies carry ``content`` as a string. Claude replies carry a list
    of content blocks when there is more than one block (thinking, text,
    tool_use); only the text blocks are part of the answer.
    """
    content = getattr(resp, "content", None)
    if content is None:
        return str(resp)
    if isinstance(content, str):
        return content
    return "".join(
        block if isinstance(block, str) else block.get("text", "")
        for block in content
        if isinstance(block, str) or (isinstance(block, dict) and block.get("type") == "text")
    )


def format_history(history: list) -> str:
    """Format conversation history for inclusion in the LLM prompt."""
    if not history:
        return ""
    lines = []
    for msg in history:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        lines.append(f"{role}: {content}")
    return "Previous conversation:\n" + "\n".join(lines) + "\n\n"


def format_ui_context(context: dict | None) -> str:
    """Format structured UI context for the LLM prompt.

    The UI sends context like:
      {"page": "statistics", "groupSize": 2, "ordering": "hot", "archiveWindow": {"lastDraws": 100}}
      {"page": "analyze", "numbers": [7,11,17,24,31,36]}
    """
    if not context:
        return ""
    return f"User's current page context:\n{json.dumps(context, ensure_ascii=False, indent=2)}\n\n"


def append_history(state: dict, response: str) -> list:
    """Append the current user message + assistant response to history, capped at HISTORY_CAP."""
    updated = list(state.get("history", []))
    updated.append({"role": "user", "content": state["message"]})
    updated.append({"role": "assistant", "content": response})
    if len(updated) > HISTORY_CAP:
        updated = updated[-HISTORY_CAP:]
    return updated


def make_retrieve_node(log_prefix: str) -> Callable[[dict], dict]:
    """Factory: create a retrieve_docs node with a given log prefix (e.g. 'analyst', 'admin_ops').

    The returned function retrieves from the tier's allowed corpora using the
    user's message as the query.

    Phase 4 — Intent-aware retrieval:
      - trivial / out_of_scope / statistics / admin_operation (high confidence) → skip RAG (0 chunks)
      - domain_explanation → docs corpus only (top_k=3)
      - ambiguous / medium confidence → docs corpus only (top_k=3)
    This avoids unnecessary embedding queries and DB round-trips for paths
    where RAG adds no value.
    """
    def retrieve_docs(state: dict) -> dict:
        emit_step("retrieve")
        user_sub = state["user_sub"]
        tier = state["tier"]
        session_id = state["session_id"]
        lang = state.get("lang")
        message = state.get("message", "")
        log.info("[%s.retrieve] START user=%s tier=%s session=%s lang=%s", log_prefix, user_sub, tier, session_id, lang)
        try:
            # Phase 4: Determine if RAG is needed based on message content.
            from app.normalizer import normalize as _normalize
            req = _normalize(
                message=message,
                lang_hint=lang,
                context=state.get("context"),
                conversation=None,
                client_intent_hint=state.get("client_intent_hint"),
            )

            # Skip RAG for deterministic paths where it adds no value.
            if req.request_kind in ("trivial", "out_of_scope"):
                log.info("[%s.retrieve] SKIP kind=%s — deterministic path, 0 RAG", log_prefix, req.request_kind)
                return {"chunks": []}

            # Statistics and admin operations with high confidence → structured
            # data from tools, no RAG needed.
            # confidence is a float [0,1]; high = >= 0.8
            if req.request_kind in ("statistics", "number_analysis", "form_generation") and req.confidence >= 0.8:
                log.info("[%s.retrieve] SKIP kind=%s confidence=%.2f — tool data, 0 RAG", log_prefix, req.request_kind, req.confidence)
                return {"chunks": []}

            if req.request_kind == "admin_operation" and req.confidence >= 0.8:
                log.info("[%s.retrieve] SKIP kind=admin_operation confidence=%.2f — typed tool, 0 RAG", log_prefix, req.confidence)
                return {"chunks": []}

            # domain_explanation and ambiguous/medium → docs only, top_k=3.
            cfg = get_tier_config(tier)
            # Only retrieve from docs (and examples for domain explanations).
            corpora = ["docs"]
            if "examples" in cfg.rag_corpora and req.request_kind == "domain_explanation":
                corpora.append("examples")

            chunks = retrieve(
                query=message,
                corpora=corpora,
                user_sub=user_sub,
                tier=tier,
                lang=lang,
                top_k=3,
            )
            log.info("[%s.retrieve] SUCCESS user=%s session=%s kind=%s chunks=%d", log_prefix, user_sub, session_id, req.request_kind, len(chunks))
            return {"chunks": chunks}
        except Exception as e:
            log.error("[%s.retrieve] ERROR user=%s session=%s msg=%s", log_prefix, user_sub, session_id, e, exc_info=True)
            raise
    return retrieve_docs


def _approval_prompt(tool: str, args: dict, lang: Optional[str]) -> str:
    """What the user is asked to approve, in the user's words."""
    he = lang == "he"
    if tool == "save_numbers":
        nums = ", ".join(str(n) for n in args.get("numbers") or [])
        will_be = args.get("will_be")
        strong = will_be[0] if isinstance(will_be, list) and will_be else None
        if he:
            return f"לשמור בארנק את המספרים {nums}" + (f" עם המספר החזק {strong}?" if strong else "?")
        return f"Save the numbers {nums}" + (f" with strong number {strong}" if strong else "") + " to your wallet?"
    if he:
        return "הפעולה הזאת משנה נתונים. לאשר?"
    return f"Agent wants to call write tool '{tool}'. This will modify data. Approve?"


def _rejection_text(tool: str, lang: Optional[str]) -> str:
    he = lang == "he"
    if tool == "save_numbers":
        return "השמירה בוטלה. המספרים לא נשמרו." if he else "The save was rejected. Your numbers were not saved."
    return "הפעולה בוטלה." if he else f"Tool call '{tool}' rejected by reviewer."


def _json_object(text: str) -> Optional[dict]:
    """The JSON object in a reply, or None."""
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        value = json.loads(text[start:end + 1])
    except (json.JSONDecodeError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def _checked_args(tool: str, new: dict, old: dict, state: dict) -> tuple[Optional[dict], Optional[str]]:
    """Check edited arguments. Returns (args, None) or (None, reason code)."""
    if tool != "save_numbers":
        return new, None
    from app.save_origin import CATEGORY_KEYS, LUCKY, MAX_NUMBER, MAX_STRONG, origin_of

    if "numbers" not in new:
        return None, "cannot"
    numbers = new.get("numbers")
    if not isinstance(numbers, list) or not numbers or any(
            not isinstance(n, int) or isinstance(n, bool) or not 1 <= n <= MAX_NUMBER for n in numbers):
        return None, "range"
    if new.get("category") and new["category"] not in CATEGORY_KEYS:
        return None, "category"
    strong = new.get("will_be")
    if isinstance(strong, int) and not isinstance(strong, bool):
        strong = [strong]
    if strong and (not isinstance(strong, list) or len(strong) != 1 or not isinstance(strong[0], int)
                   or isinstance(strong[0], bool) or not 1 <= strong[0] <= MAX_STRONG):
        return None, "strong"
    if sorted(numbers) != sorted(old.get("numbers") or []):
        # Other numbers: the category follows from where these came from.
        recent = (state.get("conversation_state") or {}).get("recent_results")
        category, will_be = origin_of(numbers, recent)
        # A strong number the edit asks for is kept, unless it is just the old one.
        if strong and strong != old.get("will_be"):
            will_be = strong
    else:
        category, will_be = new.get("category") or old.get("category") or LUCKY, strong
    if category not in CATEGORY_KEYS:
        return None, "category"
    args = {"numbers": numbers, "category": category}
    if will_be:
        args["will_be"] = will_be
    return args, None


_EDIT_NOTES = {
    "range": ("The edit was not applied: lotto numbers are between 1 and 37. The action is unchanged.",
              "העריכה לא הוחלה: מספרי הלוטו הם בין 1 ל-37. הפעולה נשארה כמו שהייתה."),
    "strong": ("The edit was not applied: the strong number is one number between 1 and 7. The action is unchanged.",
               "העריכה לא הוחלה: המספר החזק הוא מספר אחד בין 1 ל-7. הפעולה נשארה כמו שהייתה."),
    "category": ("The edit was not applied: unknown wallet category. The action is unchanged.",
                 "העריכה לא הוחלה: קטגוריה לא מוכרת בארנק. הפעולה נשארה כמו שהייתה."),
    "cannot": ("The edit could not be applied to this action. The action is unchanged.",
               "לא ניתן להחיל את העריכה על הפעולה הזאת. הפעולה נשארה כמו שהייתה."),
}


def apply_edit(state: dict, edited: str) -> dict:
    """Apply an admin's edit to the pending tool's arguments.

    JSON arguments are taken as they are. Words are sent to the LLM, word for
    word, with the pending tool and its arguments, and the LLM returns the new
    arguments for the same tool. Only the arguments can change. When the edit
    cannot be applied or fails a check, the arguments stay and `edit_note`
    says why, in the user's language.
    """
    from app.metering import meter_llm

    tool = state.get("planned_tool") or ""
    old = state.get("tool_args") or {}
    he = state.get("lang") == "he"

    @meter_llm
    def _from_words(state: dict) -> dict:
        from app.prompt_builder import build_edit_prompt
        resp = llm_invoke(get_llm(), build_edit_prompt(tool, old, edited, "he" if he else "en"))
        return {"new": _json_object(message_text(resp)),
                "_usage": getattr(resp, "usage_metadata", None),
                "_response_metadata": getattr(resp, "response_metadata", None)}

    new = _json_object(edited) if edited.lstrip().startswith("{") else None
    if new is None:
        try:
            new = _from_words(state).get("new")
        except Exception as e:
            log.error("[hitl] edit could not be applied user=%s tool=%s: %s", state.get("user_sub"), tool, e)
            new = None

    reason = "cannot"
    if new is not None and "cannot_apply" not in new:
        args, reason = _checked_args(tool, new, old, state)
        if args is not None:
            log.info("[hitl] EDIT applied user=%s session=%s tool=%s", state.get("user_sub"), state.get("session_id"), tool)
            return {"tool_args": args, "edit_note": None}
    log.info("[hitl] EDIT not applied user=%s session=%s tool=%s reason=%s",
             state.get("user_sub"), state.get("session_id"), tool, reason)
    return {"edit_note": _EDIT_NOTES[reason][he]}


def make_hitl_gate(
    log_prefix: str,
    execute_node: str,
    finalize_node: Optional[str] = None,
    extra_interrupt_fields: Optional[Callable[[dict], dict]] = None,
) -> Callable[[dict], Command]:
    """Factory: create a HITL gate node.

    Args:
        log_prefix: e.g. 'analyst', 'admin_ops' — used in log messages.
        execute_node: name of the node to goto when a tool is approved or is a read tool.
        finalize_node: name of the node to goto when no tool is planned (analyst only).
                       If None (admin_ops), a no-tool plan still goes to execute_node.
        extra_interrupt_fields: optional callable returning extra fields for the interrupt payload
                                (e.g. analyst includes the draft).

    The gate interrupts for any write tool. Read tools proceed directly. If no tool
    is planned, it routes to finalize_node (if provided) or execute_node.
    """
    def hitl_gate(state: dict) -> Command:
        planned_tool = state.get("planned_tool")
        user_sub = state["user_sub"]
        session_id = state["session_id"]

        if planned_tool and planned_tool != "none" and is_write_tool(planned_tool):
            log.info("[%s.hitl] PAUSE user=%s session=%s tool=%s — awaiting approval",
                     log_prefix, user_sub, session_id, planned_tool)
            interrupt_payload = {
                "planned_tool": planned_tool,
                "tool_args": state.get("tool_args", {}),
                "prompt": _approval_prompt(planned_tool, state.get("tool_args") or {}, state.get("lang")),
                # Why an edit was not applied, when the last one was not.
                "note": state.get("edit_note"),
            }
            if extra_interrupt_fields:
                interrupt_payload.update(extra_interrupt_fields(state))
            decision = interrupt(interrupt_payload)

            if isinstance(decision, dict) and decision.get("approved"):
                log.info("[%s.hitl] APPROVED user=%s session=%s tool=%s", log_prefix, user_sub, session_id, planned_tool)
                edited = (decision.get("edited") or "").strip()
                if edited:
                    # An edit never executes: it changes the arguments (or
                    # explains why it could not) and asks for approval again.
                    return Command(update=apply_edit(state, edited), goto="hitl_gate")
                return Command(update={"edit_note": None}, goto=execute_node)
            else:
                log.info("[%s.hitl] REJECTED user=%s session=%s tool=%s", log_prefix, user_sub, session_id, planned_tool)
                return Command(
                    update={"response": _rejection_text(planned_tool, state.get("lang"))},
                    goto=END if finalize_node is None else END,
                )

        # Read tool or no tool.
        if planned_tool and planned_tool != "none":
            log.info("[%s.hitl] READ tool proceeds user=%s session=%s tool=%s",
                     log_prefix, user_sub, session_id, planned_tool)
            return Command(update={}, goto=execute_node)

        # No tool at all.
        log.info("[%s.hitl] No tool, proceeding user=%s session=%s", log_prefix, user_sub, session_id)
        if finalize_node:
            return Command(update={}, goto=finalize_node)
        return Command(update={}, goto=execute_node)

    return hitl_gate


# Re-export END for convenience in factory closures.
from langgraph.graph import END  # noqa: E402
