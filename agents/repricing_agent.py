"""agents/repricing_agent.py — Repricing Agent.

Translates a natural language pricing instruction into a `set_price` API call.
Uses a ReAct-style LangGraph loop: model_node → tool_node → model_node → END.
"""

import uuid
from typing import Literal

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph
from langgraph.prebuilt import ToolNode

from agents.state_types import RepricingAgentState
from config import LLM_MODEL_NAME, LLM_TEMPERATURE
from utils.logger import AGENT_REPRICE, logger

# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are a pricing agent responsible for executing repricing instructions.

Your workflow MUST follow these steps in order:
1. ALWAYS call `get_current_price` first to retrieve the current listing price and MAP (Minimum Advertised Price) for the SKU-platform pair.
2. Determine the appropriate new price based on the instruction provided, ensuring it is NEVER below MAP.
3. Call `set_price` with the determined new price.
4. Report the outcome clearly in your final message.

Rules:
- You must NEVER set a price below the MAP. If the instruction would result in a price below MAP, set the price to MAP instead and explain why.
- If the API rejects the price (success=False), do not retry with the same or lower price.

Your final message MUST include ALL of the following fields in a structured format:
- action_taken: a brief description of what action was taken (e.g., "Set price to $49.99", "No change — already at target")
- old_price: the price before the action (as a number)
- new_price: the price after the action (as a number)
- success: whether the repricing was successful (true/false)
- notes: any relevant explanation, warnings, or rejection reasons

Format the final summary like this:
action_taken: <value>
old_price: <value>
new_price: <value>
success: <true|false>
notes: <value>
"""

# ---------------------------------------------------------------------------
# Tool definitions
# ---------------------------------------------------------------------------


@tool
def get_current_price(sku_id: str, platform: str) -> dict:
    """Get the current listing price and MAP for a SKU-platform pair.

    Args:
        sku_id: The SKU identifier (e.g., 'SKU-A').
        platform: The platform identifier (e.g., 'platform_a').

    Returns:
        dict with keys: sku_id, platform, current_price, map_price, timestamp.
    """
    from platform_apis.repricing_api import repricing_api
    return repricing_api.get_current_price(sku_id, platform)


@tool
def set_price(sku_id: str, platform: str, new_price: float) -> dict:
    """Set a new listing price for a SKU-platform pair.

    The API will reject any price below MAP. Always call get_current_price first.

    Args:
        sku_id: The SKU identifier (e.g., 'SKU-A').
        platform: The platform identifier (e.g., 'platform_a').
        new_price: The new price to set (must be >= MAP).

    Returns:
        dict with keys: success, old_price, new_price, timestamp.
        On failure also includes: rejection_reason.
    """
    from platform_apis.repricing_api import repricing_api
    return repricing_api.set_price(sku_id, platform, new_price)


# ---------------------------------------------------------------------------
# LLM setup
# ---------------------------------------------------------------------------

_tools_list = [get_current_price, set_price]

llm = ChatGoogleGenerativeAI(model=LLM_MODEL_NAME, temperature=LLM_TEMPERATURE)
llm_with_tools = llm.bind_tools(_tools_list)


# ---------------------------------------------------------------------------
# Graph nodes
# ---------------------------------------------------------------------------


def model_node(state: RepricingAgentState) -> dict:
    """Invoke the LLM with the current message history."""
    response = llm_with_tools.invoke(state["messages"])
    return {"messages": [response]}


def should_continue(state: RepricingAgentState) -> Literal["tools", "end"]:
    """Route to tool_node if the last message has tool calls, else end."""
    last_message = state["messages"][-1]
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "tools"
    return "end"


# ---------------------------------------------------------------------------
# Graph builder
# ---------------------------------------------------------------------------


def build_graph():
    """Build and compile the repricing agent graph with a fresh MemorySaver."""
    tool_node = ToolNode(_tools_list)

    graph = StateGraph(RepricingAgentState)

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
# Parsing helper
# ---------------------------------------------------------------------------


def _parse_final_message(content: str) -> dict:
    """Extract structured fields from the LLM's final message text.

    Returns a dict with keys: action_taken, old_price, new_price, success, notes.
    Raises ValueError if required fields cannot be parsed.
    """
    lines = content.splitlines()
    result = {}

    for line in lines:
        if ":" not in line:
            continue
        key, _, value = line.partition(":")
        key = key.strip().lower().replace(" ", "_")
        value = value.strip()

        if key == "action_taken":
            result["action_taken"] = value
        elif key == "old_price":
            result["old_price"] = float(value.replace("$", "").replace(",", ""))
        elif key == "new_price":
            result["new_price"] = float(value.replace("$", "").replace(",", ""))
        elif key == "success":
            result["success"] = value.lower() in ("true", "yes", "1")
        elif key == "notes":
            result["notes"] = value

    required = {"action_taken", "old_price", "new_price", "success", "notes"}
    missing = required - result.keys()
    if missing:
        raise ValueError(f"Missing fields in final message: {missing}")

    return result


# ---------------------------------------------------------------------------
# Public run() function
# ---------------------------------------------------------------------------


def run(
    sku_id: str,
    platform: str,
    instruction: str,
    current_data: dict | None = None,
) -> dict:
    """Execute a repricing instruction for a given SKU-platform pair.

    Args:
        sku_id: The SKU identifier.
        platform: The platform identifier.
        instruction: Natural language pricing instruction.
        current_data: Optional dict of current SKU metrics for context.

    Returns:
        dict with keys: action_taken, old_price, new_price, success, notes.
    """
    logger.start(AGENT_REPRICE, f"{sku_id}/{platform} — {instruction}", depth=1)

    try:
        graph = build_graph()

        initial_state: RepricingAgentState = {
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
            # Output fields — will be populated after parsing
            "action_taken": "",
            "old_price": 0.0,
            "new_price": 0.0,
            "success": False,
            "notes": "",
        }

        thread_id = str(uuid.uuid4())
        config = {"configurable": {"thread_id": thread_id}}

        final_state = graph.invoke(initial_state, config=config)

        # Find the last AIMessage in the conversation
        last_ai_content = ""
        for msg in reversed(final_state["messages"]):
            if isinstance(msg, AIMessage) and msg.content:
                last_ai_content = msg.content
                break

        # Attempt to parse structured output from the final message
        try:
            parsed = _parse_final_message(last_ai_content)
            result = {
                "action_taken": parsed["action_taken"],
                "old_price": parsed["old_price"],
                "new_price": parsed["new_price"],
                "success": parsed["success"],
                "notes": parsed["notes"],
            }
        except (ValueError, KeyError):
            # Parsing failed — return defaults with raw answer as notes
            result = {
                "action_taken": "completed",
                "old_price": 0.0,
                "new_price": 0.0,
                "success": False,
                "notes": last_ai_content,
            }

        logger.done(
            AGENT_REPRICE,
            f"{sku_id}/{platform} — success={result['success']} "
            f"old={result['old_price']} new={result['new_price']}",
            depth=1,
        )
        return result

    except Exception as e:
        logger.error(AGENT_REPRICE, str(e), depth=1)
        return {
            "action_taken": "error",
            "old_price": 0.0,
            "new_price": 0.0,
            "success": False,
            "notes": str(e),
        }
