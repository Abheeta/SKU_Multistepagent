"""agents/ad_spend_agent.py — Ad Spend Agent.

Translates a natural-language ad spend instruction into a campaign API call
(set_daily_budget, pause_campaign, or scale_campaign) via a LangGraph
ReAct-style graph backed by Google Gemini.
"""

import json
import re
import uuid

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph
from langgraph.prebuilt import ToolNode

from agents.state_types import AdSpendAgentState
from config import LLM_MODEL_NAME, LLM_TEMPERATURE
from utils.logger import AGENT_ADSPEND, logger

# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are an Ad Spend Agent responsible for executing campaign budget actions.

When given an instruction and current SKU/campaign data, you MUST:
1. ALWAYS call get_campaign_status first to retrieve the current campaign state.
2. Based on the instruction and current state, choose exactly ONE of:
   - set_daily_budget   — set an explicit dollar budget
   - pause_campaign     — pause the campaign (sets budget to $0)
   - scale_campaign     — multiply the current budget by a factor
3. After executing the action, respond with a final summary in this EXACT JSON format
   (do not add markdown fences, just raw JSON):

{
  "action_taken": "<set_daily_budget | pause_campaign | scale_campaign | none>",
  "old_budget": <float>,
  "new_budget": <float>,
  "success": <true | false>,
  "notes": "<brief explanation>"
}

Do not include anything outside the JSON in your final message.
"""

# ---------------------------------------------------------------------------
# Tool definitions
# ---------------------------------------------------------------------------


@tool
def get_campaign_status(sku_id: str, platform: str) -> dict:
    """Retrieve the current campaign status (budget, status, buy-box) for a SKU-platform pair."""
    from platform_apis.ad_spend_api import ad_spend_api  # lazy import

    return ad_spend_api.get_campaign_status(sku_id, platform)


@tool
def set_daily_budget(sku_id: str, platform: str, budget: float) -> dict:
    """Set the daily ad budget for a campaign to an explicit dollar amount.

    Setting budget > 0 also reactivates a paused campaign.
    """
    from platform_apis.ad_spend_api import ad_spend_api  # lazy import

    return ad_spend_api.set_daily_budget(sku_id, platform, budget)


@tool
def pause_campaign(sku_id: str, platform: str) -> dict:
    """Pause the campaign for a SKU-platform pair (sets status to 'paused' and budget to $0)."""
    from platform_apis.ad_spend_api import ad_spend_api  # lazy import

    return ad_spend_api.pause_campaign(sku_id, platform)


@tool
def scale_campaign(sku_id: str, platform: str, multiplier: float) -> dict:
    """Scale the campaign budget by multiplying the current budget by multiplier."""
    from platform_apis.ad_spend_api import ad_spend_api  # lazy import

    return ad_spend_api.scale_campaign(sku_id, platform, multiplier)


# ---------------------------------------------------------------------------
# LLM + tools setup
# ---------------------------------------------------------------------------

tools_list = [get_campaign_status, set_daily_budget, pause_campaign, scale_campaign]

llm = ChatGoogleGenerativeAI(model=LLM_MODEL_NAME, temperature=LLM_TEMPERATURE)
llm_with_tools = llm.bind_tools(tools_list)


# ---------------------------------------------------------------------------
# Graph nodes
# ---------------------------------------------------------------------------


def model_node(state: AdSpendAgentState) -> dict:
    """Invoke the LLM with the current message history."""
    response = llm_with_tools.invoke(state["messages"])
    return {"messages": [response]}


def should_continue(state: AdSpendAgentState) -> str:
    """Route to 'tools' if the last message has tool calls, else 'end'."""
    last_message = state["messages"][-1]
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "tools"
    return "end"


# ---------------------------------------------------------------------------
# Graph builder
# ---------------------------------------------------------------------------


def build_graph():
    """Build and compile the AdSpend agent graph with a fresh MemorySaver."""
    tool_node = ToolNode(tools_list)

    graph = StateGraph(AdSpendAgentState)
    graph.add_node("model_node", model_node)
    graph.add_node("tools", tool_node)

    graph.set_entry_point("model_node")
    graph.add_conditional_edges(
        "model_node",
        should_continue,
        {"tools": "tools", "end": END},
    )
    graph.add_edge("tools", "model_node")

    checkpointer = MemorySaver()
    return graph.compile(checkpointer=checkpointer)


# ---------------------------------------------------------------------------
# Result parser
# ---------------------------------------------------------------------------


def _parse_result(content: str) -> dict:
    """Extract action fields from the LLM's final message content.

    Attempts JSON parsing first; falls back to regex extraction.
    Returns a dict with keys: action_taken, old_budget, new_budget, success, notes.
    """
    # Strip optional markdown code fences
    cleaned = re.sub(r"```(?:json)?", "", content).strip()

    # Try full JSON parse
    try:
        data = json.loads(cleaned)
        return {
            "action_taken": str(data.get("action_taken", "unknown")),
            "old_budget": float(data.get("old_budget", 0.0)),
            "new_budget": float(data.get("new_budget", 0.0)),
            "success": bool(data.get("success", False)),
            "notes": str(data.get("notes", "")),
        }
    except (json.JSONDecodeError, ValueError):
        pass

    # Regex fallback
    def _find(pattern, default):
        m = re.search(pattern, content, re.IGNORECASE)
        return m.group(1).strip() if m else default

    action_taken = _find(r'"action_taken"\s*:\s*"([^"]+)"', "unknown")
    notes = _find(r'"notes"\s*:\s*"([^"]+)"', content)

    old_budget = 0.0
    m = re.search(r'"old_budget"\s*:\s*([\d.]+)', content)
    if m:
        old_budget = float(m.group(1))

    new_budget = 0.0
    m = re.search(r'"new_budget"\s*:\s*([\d.]+)', content)
    if m:
        new_budget = float(m.group(1))

    success = False
    m = re.search(r'"success"\s*:\s*(true|false)', content, re.IGNORECASE)
    if m:
        success = m.group(1).lower() == "true"

    return {
        "action_taken": action_taken,
        "old_budget": old_budget,
        "new_budget": new_budget,
        "success": success,
        "notes": notes,
    }


# ---------------------------------------------------------------------------
# Public run() entrypoint
# ---------------------------------------------------------------------------


def run(
    sku_id: str,
    platform: str,
    instruction: str,
    current_data: dict | None = None,
) -> dict:
    """Execute the ad spend agent for a given SKU, platform, and instruction.

    Returns:
        dict with keys: action_taken, old_budget, new_budget, success, notes.
    """
    logger.start(AGENT_ADSPEND, f"{sku_id} / {platform} | {instruction}", depth=1)

    try:
        graph = build_graph()
        thread_id = str(uuid.uuid4())

        initial_state: AdSpendAgentState = {
            "messages": [
                SystemMessage(content=SYSTEM_PROMPT),
                HumanMessage(
                    content=(
                        f"Instruction: {instruction}\n"
                        f"Current data: {current_data}"
                    )
                ),
            ],
            "sku_id": sku_id,
            "platform": platform,
            "instruction": instruction,
            "current_data": current_data or {},
            # Output fields — will be populated from the LLM response
            "action_taken": "",
            "old_budget": 0.0,
            "new_budget": 0.0,
            "success": False,
            "notes": "",
        }

        config = {"configurable": {"thread_id": thread_id}}
        final_state = graph.invoke(initial_state, config=config)

        # Find the last AIMessage with content
        last_content = ""
        for msg in reversed(final_state["messages"]):
            if isinstance(msg, AIMessage) and msg.content:
                last_content = msg.content
                break

        result = _parse_result(last_content)

        logger.done(
            AGENT_ADSPEND,
            f"{sku_id} / {platform} | action={result['action_taken']} success={result['success']}",
            depth=1,
        )
        return result

    except Exception as e:
        logger.error(AGENT_ADSPEND, str(e), depth=1)
        return {
            "action_taken": "error",
            "success": False,
            "notes": str(e),
            "old_budget": 0.0,
            "new_budget": 0.0,
        }
