"""agents/approval_agent.py — Human-in-the-loop approval gate using LangGraph interrupt().

Flow:
  present_plan_node → model_node → should_continue_approval()
                                 → "tools"        → tool_node → END  (revision requested)
                                 → "approved_end" → END               (approved)
                                 → "ask_human"    → present_plan_node (multi-turn loop)
"""

from agents.state_types import ApprovalState
from utils.logger import logger, AGENT_APPROVAL
from config import LLM_MODEL_NAME, LLM_TEMPERATURE, MAX_APPROVAL_CYCLES
from utils.rate_limiter import rate_limiter
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import interrupt, Command
from langgraph.errors import GraphInterrupt
from langchain_google_genai import ChatGoogleGenerativeAI


# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

APPROVAL_SYSTEM_PROMPT = """You are an Approval Agent responsible for reviewing a proposed action plan with the manager.

Your role:
1. Wait for the manager's response (provided as a HumanMessage).
2. If the manager says "approve", "yes", "looks good", or any equivalent affirmation → respond with exactly "APPROVED".
3. If the manager says "reject", "no", expresses concerns, or requests changes → call the `request_plan_revision` tool with a clear reason summarizing the manager's concern.
4. If the manager asks a clarifying question → answer it clearly and informatively, then ask again whether they approve or reject the plan.

Be concise and professional. Do not act on your own judgment — only reflect the manager's decision."""


# ---------------------------------------------------------------------------
# Tool
# ---------------------------------------------------------------------------

@tool
def request_plan_revision(reason: str) -> str:
    """Signal that the plan needs revision. Use this when the manager rejects the plan."""
    return f"REVISION_REQUESTED: {reason}"


# ---------------------------------------------------------------------------
# LLM setup
# ---------------------------------------------------------------------------

llm = ChatGoogleGenerativeAI(model=LLM_MODEL_NAME, temperature=LLM_TEMPERATURE)
llm_with_tools = llm.bind_tools([request_plan_revision])


# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------

def present_plan_node(state: ApprovalState) -> dict:
    """Display the plan to the manager and wait for their response via interrupt()."""
    logger.approval_box(
        plan=state["plan"],
        reasoning=state["reasoning"],
        evidence=", ".join(state.get("evidence", [])),
        actions=", ".join(a["instruction"] for a in state.get("proposed_actions", [])),
    )
    logger.start(AGENT_APPROVAL, "waiting for manager...", depth=1)

    interrupt_value = interrupt("Waiting for manager approval")

    return {"messages": [HumanMessage(content=str(interrupt_value))]}


def model_node(state: ApprovalState) -> dict:
    """Invoke the LLM to evaluate the manager's response."""
    rate_limiter.throttle()
    response = llm_with_tools.invoke(state["messages"])
    return {"messages": [response]}


tool_node = ToolNode([request_plan_revision])


# ---------------------------------------------------------------------------
# Routing
# ---------------------------------------------------------------------------

def should_continue_approval(state: ApprovalState) -> str:
    """Decide next step based on the last message from the LLM."""
    last_message = state["messages"][-1]

    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        # LLM called a tool — the only tool is request_plan_revision, so this means rejected
        return "tools"

    content = last_message.content or ""
    if "approved" in content.lower():
        return "approved_end"

    # LLM answered a question or asked for clarification — loop back for another human turn
    return "ask_human"


# ---------------------------------------------------------------------------
# Graph builder
# ---------------------------------------------------------------------------

def build_approval_graph(memory: MemorySaver):
    builder = StateGraph(ApprovalState)

    builder.add_node("present_plan_node", present_plan_node)
    builder.add_node("model_node", model_node)
    builder.add_node("tool_node", tool_node)

    builder.set_entry_point("present_plan_node")

    builder.add_edge("present_plan_node", "model_node")
    builder.add_conditional_edges(
        "model_node",
        should_continue_approval,
        {
            "tools": "tool_node",
            "approved_end": END,
            "ask_human": "present_plan_node",
        },
    )
    builder.add_edge("tool_node", END)

    return builder.compile(checkpointer=memory)


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------

_approval_graph = None
_approval_memory = None


def get_approval_graph():
    global _approval_graph, _approval_memory
    if _approval_graph is None:
        _approval_memory = MemorySaver()
        _approval_graph = build_approval_graph(_approval_memory)
    return _approval_graph, _approval_memory


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def run_approval(
    plan: str,
    reasoning: str,
    evidence: list[str],
    proposed_actions: list[dict],
    thread_id: str,
) -> dict:
    """Run the HITL approval flow.

    Returns a dict with keys:
      - approved (bool)
      - revision_reason (str)
    """
    graph, memory = get_approval_graph()

    config = {"configurable": {"thread_id": thread_id}}

    initial_state: ApprovalState = {
        "messages": [SystemMessage(content=APPROVAL_SYSTEM_PROMPT)],
        "plan": plan,
        "reasoning": reasoning,
        "evidence": evidence,
        "proposed_actions": proposed_actions,
        "approved": False,
        "revision_reason": "",
    }

    result = None
    current_input = initial_state
    attempt = 1

    while True:
        try:
            result = graph.invoke(current_input, config=config)
            break  # graph completed without interrupt
        except GraphInterrupt:
            human_text = logger.approval_prompt(attempt, MAX_APPROVAL_CYCLES)
            current_input = Command(resume=human_text)
            attempt += 1

    # ------------------------------------------------------------------
    # Determine outcome from final messages
    # ------------------------------------------------------------------
    approved = False
    revision_reason = ""

    if result:
        messages = result.get("messages", [])

        # Check for a tool message containing REVISION_REQUESTED
        for msg in messages:
            if isinstance(msg, ToolMessage):
                content = msg.content or ""
                if "REVISION_REQUESTED:" in content:
                    revision_reason = content.split("REVISION_REQUESTED:", 1)[1].strip()
                    break

        if not revision_reason:
            # Look for APPROVED in the last AI message
            for msg in reversed(messages):
                if isinstance(msg, AIMessage):
                    if "approved" in (msg.content or "").lower():
                        approved = True
                    break

    if approved:
        logger.done(AGENT_APPROVAL, "approved", depth=1)
    else:
        logger.error(AGENT_APPROVAL, f'rejected — "{revision_reason}"', depth=1)

    return {"approved": approved, "revision_reason": revision_reason}
