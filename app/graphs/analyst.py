"""Analyst worker subgraph.

Multi-step RAG + autonomous analysis with HITL on write tool calls.

Used by paid and admin tiers. The LLM drafts an analysis and may decide
to call tools. If a planned tool writes/updates/deletes data (e.g.
save_numbers), the graph pauses for human approval before executing.
Read-only tools (generate_form, get_statistics, analyze) execute
without HITL.
"""

from __future__ import annotations

import logging
from typing import Optional

from langgraph.graph import StateGraph, START, END
from typing_extensions import TypedDict

from app.config.settings import get_tier_config
from app.llm.router import get_llm
from app.llm.limiter import llm_invoke, llm_stream_invoke
from app.metering import meter_llm
from app.prompt_builder import build_prompt, format_run_data
from app.renderer import render_structured_result
from app.graphs.common import (
    format_history,
    append_history,
    make_retrieve_node,
    make_hitl_gate,
    emit_step,
    message_text,
)
from app.graphs.tool_parser import parse_tool_call
from app.save_origin import LUCKY, MAX_NUMBER, is_explicit_lucky, origin_of, remember

log = logging.getLogger(__name__)


class AnalystState(TypedDict):
    user_sub: str
    tier: str
    session_id: str
    message: str
    jwt_token: str
    chunks: list
    history: list
    context: Optional[dict]           # structured UI context
    lang: Optional[str]
    draft: Optional[str]
    planned_tool: Optional[str]       # tool name the LLM decided to call
    tool_args: Optional[dict]         # arguments for the planned tool
    tool_result: Optional[dict]
    response: Optional[str]
    client_intent_hint: Optional[str]
    # Shared with the supervisor: the last request and the number results shown.
    prev_conversation_state: Optional[dict]
    conversation_state: Optional[dict]
    edit_note: Optional[str]            # why the last edit at the approval step was not applied


retrieve_docs = make_retrieve_node("analyst")


@meter_llm
def draft_analysis(state: AnalystState) -> dict:
    """Draft an analysis using the global LLM with retrieved context + conversation history.

    The LLM may decide to call a tool. If so, it responds with:
      TOOL: <tool_name> ARGS: {"key": "value", ...}
    Otherwise it responds with a plain text analysis.
    """
    emit_step("draft")
    user_sub = state["user_sub"]
    session_id = state["session_id"]
    hist_len = len(state.get("history", []))
    log.info("[analyst.draft] START user=%s session=%s history_len=%d", user_sub, session_id, hist_len)
    from app.graphs.supervisor import _derive, _conv_state_update
    from app.normalizer import FORM_GENERATION_RE, HEBREW_FORM_GENERATION_RE
    req, res = _derive(state)
    conv = _conv_state_update(req, state)
    generates = bool(FORM_GENERATION_RE.search(state["message"]) or HEBREW_FORM_GENERATION_RE.search(state["message"]))
    if res.tool == "save_numbers" and res.execution_ready and not generates:
        # The numbers and their wallet category are already known from the
        # message and the results shown earlier: plan the save without the LLM.
        log.info("[analyst.draft] SAVE planned by code user=%s session=%s args=%s", user_sub, session_id, res.args)
        return {"draft": "", "planned_tool": "save_numbers", "tool_args": _save_args(res.args), **conv}
    try:
        from app.llm.config_store import get_llm_with_tools
        from app.tools.registry import get_tool_definitions
        from app.graphs.tool_parser import parse_tool_call_native

        llm = get_llm()
        cfg = get_tier_config(state["tier"])
        tools_str = ", ".join(cfg.allowed_tools)
        hist = format_history(state.get("history", []))
        lang = state.get("lang") or "en"

        # Phase 5: use compact planner prompt.
        prompt = build_prompt(
            route="ambiguous_planner",
            language=lang,
            user_message=state["message"],
            knowledge="\n".join(c["text"] for c in state.get("chunks") or []),
            authorized_tools=tools_str,
            history=hist,
        )

        # Try native function calling first (bind_tools), fall back to text parsing.
        # Only pass tools that the user's tier is authorized for.
        all_defs = get_tool_definitions()
        authorized_defs = [d for d in all_defs if d["name"] in cfg.allowed_tools]
        llm_with_tools = get_llm_with_tools(llm, authorized_defs)
        resp = llm_invoke(llm_with_tools, prompt)
        content = message_text(resp)

        # Try native parsing first (from AIMessage.tool_calls), fall back to text.
        planned_tool, tool_args = parse_tool_call_native(resp)
        if planned_tool is None:
            # No native tool call — try text-based parsing.
            planned_tool, tool_args = parse_tool_call(content)
        if planned_tool and planned_tool.lower() == "none":
            planned_tool = "none"

        if planned_tool == "save_numbers":
            # The LLM chose to save: the category still comes from the code.
            recent = conv["conversation_state"]["recent_results"]
            numbers = [n for n in (tool_args or {}).get("numbers") or [] if isinstance(n, int)]
            category, will_be = origin_of(numbers, recent)
            if is_explicit_lucky(state["message"]):
                category, will_be = LUCKY, None
            tool_args = _save_args({"numbers": numbers, "category": category, "will_be": will_be})
            if not numbers or any(not 1 <= n <= MAX_NUMBER for n in numbers):
                # The server would refuse this save: ask instead of pausing for approval.
                planned_tool, tool_args = "none", {}
                content = ("מספרי הלוטו הם בין 1 ל-37. אילו מספרים תרצה לשמור?" if lang == "he"
                           else "Lotto numbers are between 1 and 37. Which numbers would you like to save?")

        log.info("[analyst.draft] SUCCESS user=%s session=%s planned_tool=%s", user_sub, session_id, planned_tool)
        return {
            **conv,
            "draft": content,
            "planned_tool": planned_tool,
            "tool_args": tool_args,
            "_usage": getattr(resp, "usage_metadata", None),
            "_response_metadata": getattr(resp, "response_metadata", None),
        }
    except Exception as e:
        log.error("[analyst.draft] ERROR user=%s session=%s msg=%s", user_sub, session_id, e, exc_info=True)
        raise


def _save_args(args: dict) -> dict:
    """The arguments of a save: numbers, category and, for a form, its strong number."""
    out = {"numbers": args.get("numbers") or [], "category": args.get("category") or LUCKY}
    if args.get("will_be"):
        out["will_be"] = args["will_be"]
    return out


def _analyst_interrupt_fields(state: AnalystState) -> dict:
    return {"draft": state.get("draft", "")}


maybe_hitl = make_hitl_gate("analyst", execute_node="execute_tool", finalize_node="finalize",
                            extra_interrupt_fields=_analyst_interrupt_fields)


def execute_tool(state: AnalystState) -> dict:
    """Execute the planned tool (read or write, already approved if write)."""
    emit_step("execute_tool")
    planned_tool = state.get("planned_tool")
    tool_args = state.get("tool_args", {})
    jwt_token = state.get("jwt_token", "")
    user_sub = state["user_sub"]
    session_id = state["session_id"]

    if not planned_tool:
        return {"tool_result": None}

    log.info("[analyst.execute] START user=%s session=%s tool=%s args=%s", user_sub, session_id, planned_tool, tool_args)
    from app.tool_executor import execute_tool as _execute
    try:
        # Single dispatcher: JWT re-authorization + full tool coverage.
        # Unauthorized/unknown tools become error results, not crashes.
        result = _execute(planned_tool, tool_args, jwt_token)
        log.info("[analyst.execute] SUCCESS user=%s session=%s tool=%s", user_sub, session_id, planned_tool)
        return {"tool_result": result}
    except PermissionError as e:
        log.warning("[analyst.execute] DENIED user=%s session=%s tool=%s: %s", user_sub, session_id, planned_tool, e)
        return {"tool_result": {"error": str(e), "tool": planned_tool, "denied": True}}
    except Exception as e:
        log.error("[analyst.execute] ERROR user=%s session=%s tool=%s msg=%s", user_sub, session_id, planned_tool, e, exc_info=True)
        return {"tool_result": {"error": str(e), "tool": planned_tool}}


# Tools whose result is rendered by a fixed template in app/renderer.py.
_TEMPLATE_TOOLS = frozenset({
    "save_numbers", "list_saved_numbers", "get_statistics", "generate_form", "analyze", "simulate",
    "get_latest_draw",
})


def _render_template(tool: str, result, args: dict, lang: str) -> str:
    """Render a tool result with its fixed template (zero LLM)."""
    if tool == "get_statistics" and isinstance(result, dict) and "error" not in result:
        # The heading names the group size and hot/cold, which are in the
        # request, not in the result.
        asked = {
            "how_many": args.get("how_many", 10),
            "group_size": args.get("group_size", args.get("form_type", 2)),
            "strength": args.get("strength", "hot"),
        }
        result = {**asked, **result}
    return render_structured_result(tool, result, lang)


@meter_llm
def finalize(state: AnalystState) -> dict:
    """Set the final response from the draft, incorporating tool results if any.
    Also appends the current exchange to conversation history for the checkpointer.

    When a tool result is present, the LLM is invoked to transform the structured
    result into concise natural language (per the grounding rules in the system prompt).
    """
    emit_step("finalize")
    user_sub = state["user_sub"]
    session_id = state["session_id"]
    draft = state.get("draft", "")
    tool_result = state.get("tool_result")
    planned_tool = state.get("planned_tool")
    lang = state.get("lang") or "en"

    resp = None
    if planned_tool in _TEMPLATE_TOOLS and isinstance(tool_result, (dict, list)):
        # These results have a fixed template: use it instead of asking the
        # LLM to describe them. The template names what the numbers are and
        # puts each number group on its own line, which the chat UI draws as
        # balls; LLM wording left lottery numbers inside sentences.
        response = _render_template(planned_tool, tool_result, state.get("tool_args") or {}, lang)
    elif tool_result:
        # Invoke the LLM to format the tool result into readable text.
        try:
            llm = get_llm()
            hist = format_history(state.get("history", []))
            run_data = format_run_data(planned_tool or "", tool_result)
            prompt = build_prompt(
                route="statistics_finalizer",
                language=lang,
                user_message=state["message"],
                run_data=run_data,
                history=hist,
            )
            # .stream() so /chat/stream emits token events for this node.
            resp = llm_stream_invoke(llm, prompt)
            response = message_text(resp)
        except Exception as e:
            log.error("[analyst.finalize] LLM formatting failed: %s — using raw result", e)
            response = f"{draft}\n\nTool result: {tool_result}"
    else:
        response = draft

    updated_history = append_history(state, response)
    conv = state.get("conversation_state")
    shown = {}
    if conv and isinstance(tool_result, dict):
        # Remember the numbers this answer showed, for a later "save the second form".
        shown = {"conversation_state": {**conv, "recent_results": remember(conv.get("recent_results"), planned_tool or "", tool_result)}}
    log.info("[analyst.finalize] SUCCESS user=%s session=%s response_len=%d", user_sub, session_id, len(response))
    return {
        **shown,
        "response": response,
        "history": updated_history,
        "_usage": getattr(resp, "usage_metadata", None) if tool_result else None,
        "_response_metadata": getattr(resp, "response_metadata", None) if tool_result else None,
    }


def build_analyst_graph():
    """Build the analyst worker subgraph."""
    g = StateGraph(AnalystState)
    g.add_node("retrieve", retrieve_docs)
    g.add_node("draft", draft_analysis)
    g.add_node("hitl_gate", maybe_hitl)
    g.add_node("execute_tool", execute_tool)
    g.add_node("finalize", finalize)

    g.add_edge(START, "retrieve")
    g.add_edge("retrieve", "draft")
    g.add_edge("draft", "hitl_gate")
    g.add_edge("execute_tool", "finalize")
    g.add_edge("finalize", END)
    return g.compile()
