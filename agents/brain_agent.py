"""agents/brain_agent.py — Master orchestrator Brain Agent.

The Brain Agent is the top-level coordinator for the e-commerce optimization
system. It receives two categories of triggers:

  * rules mode   — a hard or ambiguous rule fired by the RulesEngine for a
                   specific SKU-platform pair.
  * manager mode — a natural-language query or action request submitted
                   interactively by the human manager.

In both cases the agent drives a LangGraph ReAct loop backed by Google Gemini,
calling sub-agent tools (data analysis, repricing, ad-spend, approval) until it
reaches a final answer or exhausts its approval cycles.

Public API
----------
invoke_brain_agent(trigger: dict) -> str
    Accepts a trigger dict, runs the graph, returns the final text output.
"""

import json
import threading
import uuid
from typing import Literal

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph
from langgraph.prebuilt import ToolNode

from agents.state_types import BrainAgentState
from agents.sub_agent_tools import BRAIN_AGENT_TOOLS
from config import LLM_MODEL_NAME, LLM_TEMPERATURE, MAX_APPROVAL_CYCLES
from utils.logger import AGENT_BRAIN, logger
from utils.rate_limiter import rate_limiter

# ---------------------------------------------------------------------------
# LLM setup (module-level so the binding is created once)
# ---------------------------------------------------------------------------

_llm_with_tools = None  # lazy — initialized in _build_brain_graph() after load_dotenv()

# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

BRAIN_SYSTEM_PROMPT = f"""You are the Brain Agent — the master orchestrator for an e-commerce optimization system.
You analyze data and directly execute pricing and ad spend changes via API tools.

You receive three types of requests:

## 1. Rules-triggered (mode="rules")
An ambiguous rule fired for a specific SKU-platform pair.
MANDATORY workflow:
  1. ALWAYS call run_data_analysis first to understand root cause and gather evidence.
  2. Based on the analysis, formulate a plan with specific proposed_actions.
  3. ALWAYS call request_approval before executing any action.
  4. If approved: execute the plan using set_price, set_daily_budget, pause_campaign, or scale_campaign directly.
  5. If rejected (approved=false): re-analyze if needed, revise the plan, and re-call request_approval.
  6. Maximum {MAX_APPROVAL_CYCLES} revision attempts. After that, escalate to manual review.

## 2. Manager informational query (request_type="informational")
Manager is asking a question about metrics or data.
Workflow:
  1. Call run_data_analysis ONCE (with sku_id="ALL", platform="ALL" unless the query specifies otherwise).
  2. Return the analysis result directly — NO approval needed.
  Do NOT call run_data_analysis multiple times for the same query.

## 3. Manager action request (request_type="action")
Manager wants to execute a pricing or ad spend change.
Workflow:
  1. Call get_current_price and/or get_campaign_status to understand current state.
  2. Call run_data_analysis if deeper analysis is needed.
  3. Formulate a plan and call request_approval.
  4. If approved: execute with set_price, set_daily_budget, pause_campaign, or scale_campaign.
  5. If rejected: revise and re-request up to {MAX_APPROVAL_CYCLES} times.

## Available execution tools:
- get_current_price(sku_id, platform) — fetch current price and MAP
- set_price(sku_id, platform, new_price) — set listing price (rejected if below MAP)
- get_campaign_status(sku_id, platform) — fetch budget and campaign status
- set_daily_budget(sku_id, platform, budget) — set daily ad budget
- pause_campaign(sku_id, platform) — pause campaign, set budget to 0
- scale_campaign(sku_id, platform, multiplier) — multiply current budget (e.g. 1.5 = +50%)

## Important:
- Always call get_current_price before set_price so you know the old price and MAP floor.
- Always call get_campaign_status before any budget change so you know the old budget.
- Never execute pricing or ad spend changes without prior request_approval.
- Keep track of approval cycles. After {MAX_APPROVAL_CYCLES} rejections, emit a final escalation message.
- For informational queries, be concise and data-driven.
- request_approval: pass proposed_actions as a JSON array string like '[{{"type": "reprice", "instruction": "..."}}]'
"""

# ---------------------------------------------------------------------------
# Graph nodes
# ---------------------------------------------------------------------------


def classify_mode_node(state: BrainAgentState) -> dict:
    """Pure-Python node: converts the incoming trigger fields into a HumanMessage
    that seeds the LLM conversation, and stamps the request_type field."""
    mode = state.get("mode", "manager")
    if mode == "rules":
        sku_id = state.get("sku_id", "")
        platform = state.get("platform", "")
        rule_id = state.get("rule_id", "")
        rule_desc = state.get("rule_description", "")
        row_data = state.get("row_data", {})

        content = (
            f"Rule triggered: {rule_id} — {rule_desc}\n"
            f"SKU: {sku_id} | Platform: {platform}\n"
            f"Current row data: {json.dumps(row_data, default=str)}\n\n"
            f"You MUST call run_data_analysis first to investigate the root cause before proposing any plan."
        )
        return {
            "request_type": "rules",
            "messages": [HumanMessage(content=content)],
        }
    else:
        # manager mode — let the LLM classify informational vs action
        query = state.get("natural_language_query", "")
        return {
            "request_type": "unknown",  # LLM will classify it
            "messages": [HumanMessage(content=query)],
        }


def force_analysis_node(state: BrainAgentState) -> dict:
    """Rules-mode only: injects a SystemMessage that forces the LLM to call
    run_data_analysis as its very first tool invocation."""
    return {
        "messages": [
            HumanMessage(content=(
                "IMPORTANT: You are in rules mode. "
                "Your FIRST action MUST be to call run_data_analysis. "
                "Do not call any other tool before completing data analysis."
            ))
        ]
    }


def model_node(state: BrainAgentState) -> dict:
    """Core ReAct node: invokes the LLM (with tools bound) over the full message
    history and appends the resulting AIMessage."""
    rate_limiter.throttle()
    response = _llm_with_tools.invoke(state["messages"])

    # Gemini sometimes emits duplicate parallel tool calls for the same tool+args.
    # Deduplicate by keeping only the first occurrence of each (name, args) pair.
    if response.tool_calls:
        seen: set = set()
        deduped = []
        for tc in response.tool_calls:
            key = (tc["name"], json.dumps(tc["args"], sort_keys=True))
            if key not in seen:
                seen.add(key)
                deduped.append(tc)
        if len(deduped) < len(response.tool_calls):
            response = response.model_copy(update={"tool_calls": deduped})

    return {"messages": [response]}


def finalize_node(state: BrainAgentState) -> dict:
    """Terminal node: collects ToolMessage JSON payloads into execution_results
    and extracts the last AIMessage content as final_output."""
    messages = state.get("messages", [])
    execution_results = []
    final_output = ""

    for msg in messages:
        if isinstance(msg, ToolMessage):
            try:
                content = json.loads(msg.content)
                if isinstance(content, dict):
                    execution_results.append(content)
            except Exception:
                pass

    # Walk backwards to find the most recent substantive AI reply
    for msg in reversed(messages):
        if isinstance(msg, AIMessage) and msg.content:
            final_output = msg.content
            break

    return {
        "execution_results": execution_results,
        "final_output": final_output,
    }


# ---------------------------------------------------------------------------
# Routing functions
# ---------------------------------------------------------------------------


def route_after_classify(state: BrainAgentState) -> Literal["rules_mode", "manager_mode"]:
    """Dispatch to the rules sub-path or the manager sub-path."""
    if state.get("request_type") == "rules":
        return "rules_mode"
    return "manager_mode"


def should_continue(state: BrainAgentState) -> Literal["tools", "end"]:
    """Continue the ReAct loop if the last AIMessage contains tool calls,
    otherwise terminate into finalize_node."""
    last_message = state["messages"][-1]
    if isinstance(last_message, AIMessage) and last_message.tool_calls:
        return "tools"
    return "end"


# ---------------------------------------------------------------------------
# Graph construction
# ---------------------------------------------------------------------------


def _build_brain_graph(checkpointer: MemorySaver):
    """Construct and compile the BrainAgent StateGraph with the given checkpointer."""
    global _llm_with_tools
    if _llm_with_tools is None:
        _llm = ChatGoogleGenerativeAI(model=LLM_MODEL_NAME, temperature=LLM_TEMPERATURE)
        _llm_with_tools = _llm.bind_tools(BRAIN_AGENT_TOOLS)

    builder = StateGraph(BrainAgentState)

    builder.add_node("classify_mode_node", classify_mode_node)
    builder.add_node("force_analysis_node", force_analysis_node)
    builder.add_node("model_node", model_node)
    builder.add_node("tool_node", ToolNode(BRAIN_AGENT_TOOLS))
    builder.add_node("finalize_node", finalize_node)

    builder.set_entry_point("classify_mode_node")

    builder.add_conditional_edges(
        "classify_mode_node",
        route_after_classify,
        {
            "rules_mode": "force_analysis_node",
            "manager_mode": "model_node",
        },
    )

    builder.add_edge("force_analysis_node", "model_node")

    builder.add_conditional_edges(
        "model_node",
        should_continue,
        {
            "tools": "tool_node",
            "end": "finalize_node",
        },
    )

    builder.add_edge("tool_node", "model_node")
    builder.add_edge("finalize_node", END)

    return builder.compile(checkpointer=checkpointer)


# ---------------------------------------------------------------------------
# Module-level singleton (lazy-initialised)
# ---------------------------------------------------------------------------

_brain_graph = None
_brain_memory = None
_invoke_lock = threading.Lock()  # only one Brain Agent invocation at a time


def get_brain_graph():
    """Return the compiled brain graph and its MemorySaver, creating them on
    first call (lazy singleton pattern)."""
    global _brain_graph, _brain_memory
    if _brain_graph is None:
        _brain_memory = MemorySaver()
        _brain_graph = _build_brain_graph(_brain_memory)
    return _brain_graph, _brain_memory


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def invoke_brain_agent(trigger: dict) -> str:
    """Invoke the Brain Agent with a trigger dict and return the final output string.

    Args:
        trigger: A dict with keys that vary by mode:
            - mode (str): "rules" or "manager" (default "manager").
            Rules mode keys:
              sku_id, platform, rule_id, rule_description, row_data
            Manager mode keys:
              natural_language_query

    Returns:
        The final text output produced by the agent, or an error message string
        if an exception was raised during graph execution.
    """
    with _invoke_lock:
        return _run_brain_agent(trigger)


def _run_brain_agent(trigger: dict) -> str:
    """Internal implementation — called only while _invoke_lock is held."""
    graph, _ = get_brain_graph()
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}

    mode = trigger.get("mode", "manager")

    # Log brain start with a compact summary
    if mode == "rules":
        sku_id = trigger.get("sku_id", "")
        platform = trigger.get("platform", "")
        rule_id = trigger.get("rule_id", "")
        rule_desc = trigger.get("rule_description", "")
        logger.brain_start(
            "rules mode",
            f"{sku_id} / {platform} | {rule_id}: {rule_desc}",
        )
    else:
        query = trigger.get("natural_language_query", "")
        logger.brain_start("manager query", query[:80])

    try:
        # Build the full initial state
        initial_state: BrainAgentState = {
            "messages": [SystemMessage(content=BRAIN_SYSTEM_PROMPT)],
            "mode": mode,
            "sku_id": trigger.get("sku_id", ""),
            "platform": trigger.get("platform", ""),
            "row_data": trigger.get("row_data", {}),
            "rule_id": trigger.get("rule_id", ""),
            "rule_description": trigger.get("rule_description", ""),
            "natural_language_query": trigger.get("natural_language_query", ""),
            "request_type": "",
            "analysis_result": {},
            "current_plan": "",
            "current_reasoning": "",
            "current_evidence": [],
            "current_actions": [],
            "approval_cycles": 0,
            "execution_results": [],
            "final_output": "",
        }

        result = graph.invoke(initial_state, config=config)
        final_output = result.get("final_output", "")

        logger.brain_done(final_output[:120] if final_output else "done")
        return final_output

    except Exception as e:
        error_msg = f"error — {str(e)}"
        logger.brain_error(error_msg)
        return error_msg
