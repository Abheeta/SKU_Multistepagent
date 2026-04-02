"""agents/data_analysis_agent.py — LangGraph StateGraph for data analysis.

Answers root-cause analysis and metric/narrative queries using tools that pull
from the DataSimulator and perform statistical calculations locally.
"""

import json
import statistics
import uuid
from typing import Literal

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph
from langgraph.prebuilt import ToolNode

from agents.state_types import DataAnalysisState
from config import DEFAULT_HISTORY_WINDOW, LLM_MODEL_NAME, LLM_TEMPERATURE
from utils.logger import AGENT_ANALYSIS, logger
from utils.rate_limiter import rate_limiter

# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = (
    "You are a data analysis agent for an e-commerce repricing system. "
    "You have access to tools that retrieve historical SKU data and compute statistics. "
    "IMPORTANT: You MUST call at least one tool before forming any conclusion or answer.\n\n"
    "When asked about root causes:\n"
    "  - Identify the primary root cause based on data evidence.\n"
    "  - List specific key evidence from the data that supports your conclusion.\n"
    "  - Rate your confidence as low, medium, or high.\n"
    "  - Suggest concrete actionable levers the team can pull.\n"
    "  - Format your response with clear sections: "
    "root_cause, key_evidence, confidence, recommended_levers.\n\n"
    "When asked about metrics or general queries:\n"
    "  - Use the compute_metrics or calculate_stats tools to obtain actual values.\n"
    "  - Report the metric values and provide a concise narrative summary.\n\n"
    "Keep responses factual, concise, and grounded in the data you retrieve from tools."
)

# ---------------------------------------------------------------------------
# Tool definitions
# ---------------------------------------------------------------------------

@tool
def get_historical_data(sku_id: str, platform: str, n: int) -> list[dict]:
    """Retrieve historical data rows for a SKU-platform pair.

    Args:
        sku_id: The SKU identifier (e.g. 'SKU-A') or 'ALL' for all SKUs.
        platform: The platform identifier (e.g. 'platform_a') or 'ALL' for all platforms.
        n: Number of most recent rows to return.

    Returns:
        A list of data row dicts.
    """
    from simulator.data_simulator import simulator

    logger.step(f"fetch history  sku={sku_id}  platform={platform}  rows={n}", depth=2)
    rows = simulator.get_history(sku_id, platform, n)
    logger.step(f"fetched {len(rows)} rows", depth=2)
    return rows


@tool
def calculate_stats(data: list[dict], field: str) -> dict:
    """Calculate descriptive statistics for a numeric field across data rows.

    Trend is determined by comparing the mean of the second half of the data
    against the mean of the first half: 'up' if the recent mean is higher,
    'down' if lower, 'flat' if equal.

    Args:
        data: List of data row dicts (as returned by get_historical_data).
        field: The field name to compute statistics for.

    Returns:
        A dict with keys: mean, std, min, max, trend, count.
    """
    logger.step(f"calculate_stats  field={field}  rows={len(data)}", depth=2)
    values = [row[field] for row in data if field in row and row[field] is not None]

    if not values:
        return {"mean": None, "std": None, "min": None, "max": None, "trend": "flat", "count": 0}

    count = len(values)
    mean_val = statistics.mean(values)
    std_val = statistics.pstdev(values) if count > 1 else 0.0
    min_val = min(values)
    max_val = max(values)

    # Trend: compare mean of second half vs first half
    mid = count // 2
    if mid == 0:
        trend = "flat"
    else:
        first_half = values[:mid]
        second_half = values[mid:]
        first_mean = statistics.mean(first_half)
        second_mean = statistics.mean(second_half)
        if second_mean > first_mean:
            trend = "up"
        elif second_mean < first_mean:
            trend = "down"
        else:
            trend = "flat"

    result = {
        "mean": mean_val,
        "std": std_val,
        "min": min_val,
        "max": max_val,
        "trend": trend,
        "count": count,
    }
    logger.step(f"  → {field}: mean={mean_val:.4g}  min={min_val:.4g}  max={max_val:.4g}  trend={trend}", depth=2)
    return result


@tool
def compare_periods(data: list[dict], field: str, period_a_n: int, period_b_n: int) -> dict:
    """Compare a field's mean across two consecutive time windows.

    period_a_n is the recent window (last N rows); period_b_n is the older window
    taken from just before the recent window.

    Args:
        data: List of data row dicts sorted oldest-first.
        field: The field name to compare.
        period_a_n: Number of rows for the recent period (period A).
        period_b_n: Number of rows for the older period (period B).

    Returns:
        A dict with keys: recent_mean, older_mean, delta, delta_pct, direction.
    """
    logger.step(f"compare_periods  field={field}  recent={period_a_n}  older={period_b_n}  rows={len(data)}", depth=2)
    values = [row[field] for row in data if field in row and row[field] is not None]

    if len(values) < period_a_n + period_b_n:
        # Use what we have, splitting proportionally
        total = len(values)
        if total == 0:
            return {
                "recent_mean": None,
                "older_mean": None,
                "delta": None,
                "delta_pct": None,
                "direction": "flat",
            }
        split = max(1, total // 2)
        period_a_values = values[-split:]
        period_b_values = values[: -split] if len(values) > split else []
    else:
        period_a_values = values[-period_a_n:]
        period_b_values = values[-(period_a_n + period_b_n) : -period_a_n]

    recent_mean = statistics.mean(period_a_values) if period_a_values else None
    older_mean = statistics.mean(period_b_values) if period_b_values else None

    if recent_mean is None or older_mean is None:
        return {
            "recent_mean": recent_mean,
            "older_mean": older_mean,
            "delta": None,
            "delta_pct": None,
            "direction": "flat",
        }

    delta = recent_mean - older_mean
    delta_pct = (delta / older_mean * 100) if older_mean != 0 else None

    if delta > 0:
        direction = "up"
    elif delta < 0:
        direction = "down"
    else:
        direction = "flat"

    pct_str = f"{delta_pct:+.2f}%" if delta_pct is not None else "n/a"
    logger.step(f"  → {field}: recent={recent_mean:.4g}  older={older_mean:.4g}  Δ={pct_str}  {direction}", depth=2)
    return {
        "recent_mean": recent_mean,
        "older_mean": older_mean,
        "delta": delta,
        "delta_pct": delta_pct,
        "direction": direction,
    }


@tool
def compute_metrics(data: list[dict], metrics: list[str]) -> dict:
    """Compute one or more business metrics from historical data rows.

    Supported metrics:
      - roas: mean(net_realized_price * sales_velocity) / mean(ad_spend_per_sku)
      - true_roas: mean(contribution_margin * sales_velocity) / mean(ad_spend_per_sku)
      - gross_revenue: mean(net_realized_price * sales_velocity)
      - gross_margin_pct: (mean(net_realized_price) - mean(landed_cost)) / mean(net_realized_price) * 100
      - contribution_margin_pct: mean(contribution_margin) / mean(net_realized_price) * 100
      - ad_spend_pct: mean(ad_spend_per_sku) / mean(net_realized_price) * 100
      - pre_ad_margin_pct: mean(pre_ad_contribution_margin) / mean(net_realized_price) * 100

    Args:
        data: List of data row dicts.
        metrics: List of metric name strings to compute.

    Returns:
        A dict mapping each requested metric name to its computed value (or None
        if denominator is zero or data is missing).
    """

    def safe_div(numerator, denominator):
        if denominator == 0 or denominator is None:
            return None
        return numerator / denominator

    def field_mean(field: str):
        values = [row[field] for row in data if field in row and row[field] is not None]
        if not values:
            return None
        return statistics.mean(values)

    def product_mean(field_a: str, field_b: str):
        products = [
            row[field_a] * row[field_b]
            for row in data
            if field_a in row and field_b in row
            and row[field_a] is not None and row[field_b] is not None
        ]
        if not products:
            return None
        return statistics.mean(products)

    logger.step(f"compute_metrics  metrics={metrics}  rows={len(data)}", depth=2)
    result: dict = {}

    for metric in metrics:
        if metric == "roas":
            numerator = product_mean("net_realized_price", "sales_velocity")
            denominator = field_mean("ad_spend_per_sku")
            result["roas"] = safe_div(numerator, denominator)

        elif metric == "true_roas":
            numerator = product_mean("contribution_margin", "sales_velocity")
            denominator = field_mean("ad_spend_per_sku")
            result["true_roas"] = safe_div(numerator, denominator)

        elif metric == "gross_revenue":
            result["gross_revenue"] = product_mean("net_realized_price", "sales_velocity")

        elif metric == "gross_margin_pct":
            mean_price = field_mean("net_realized_price")
            mean_cost = field_mean("landed_cost")
            if mean_price is None or mean_cost is None:
                result["gross_margin_pct"] = None
            else:
                result["gross_margin_pct"] = safe_div(
                    (mean_price - mean_cost), mean_price
                )
                if result["gross_margin_pct"] is not None:
                    result["gross_margin_pct"] *= 100

        elif metric == "contribution_margin_pct":
            mean_cm = field_mean("contribution_margin")
            mean_price = field_mean("net_realized_price")
            value = safe_div(mean_cm, mean_price)
            result["contribution_margin_pct"] = value * 100 if value is not None else None

        elif metric == "ad_spend_pct":
            mean_ad = field_mean("ad_spend_per_sku")
            mean_price = field_mean("net_realized_price")
            value = safe_div(mean_ad, mean_price)
            result["ad_spend_pct"] = value * 100 if value is not None else None

        elif metric == "pre_ad_margin_pct":
            mean_pre_ad = field_mean("pre_ad_contribution_margin")
            mean_price = field_mean("net_realized_price")
            value = safe_div(mean_pre_ad, mean_price)
            result["pre_ad_margin_pct"] = value * 100 if value is not None else None

        else:
            result[metric] = None  # Unknown metric

    for k, v in result.items():
        val_str = f"{v:.4g}" if isinstance(v, float) else str(v)
        logger.step(f"  → {k} = {val_str}", depth=2)
    return result


# ---------------------------------------------------------------------------
# LLM + tools setup
# ---------------------------------------------------------------------------

tools_list = [get_historical_data, calculate_stats, compare_periods, compute_metrics]

llm = ChatGoogleGenerativeAI(model=LLM_MODEL_NAME, temperature=LLM_TEMPERATURE)
llm_with_tools = llm.bind_tools(tools_list)

# ---------------------------------------------------------------------------
# Graph nodes
# ---------------------------------------------------------------------------


def model_node(state: DataAnalysisState) -> dict:
    """Invoke the LLM with the current message history."""
    rate_limiter.throttle()
    try:
        response = llm_with_tools.invoke(state["messages"])
    except Exception as exc:
        logger.error(AGENT_ANALYSIS, f"LLM call failed: {exc}", depth=1)
        raise
    return {"messages": [response]}


def should_continue(state: DataAnalysisState) -> Literal["tools", "end"]:
    """Route to tool execution if there are pending tool calls, else end."""
    last_message = state["messages"][-1]
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "tools"
    return "end"


tool_node = ToolNode(tools_list)

# ---------------------------------------------------------------------------
# Graph builder
# ---------------------------------------------------------------------------


def build_graph():
    """Build and compile a fresh DataAnalysis StateGraph with a new MemorySaver."""
    graph_builder = StateGraph(DataAnalysisState)

    graph_builder.add_node("model_node", model_node)
    graph_builder.add_node("tools", tool_node)

    graph_builder.set_entry_point("model_node")

    graph_builder.add_conditional_edges(
        "model_node",
        should_continue,
        {"tools": "tools", "end": END},
    )
    graph_builder.add_edge("tools", "model_node")

    checkpointer = MemorySaver()
    return graph_builder.compile(checkpointer=checkpointer)


# ---------------------------------------------------------------------------
# Public run() function
# ---------------------------------------------------------------------------


def run(
    sku_id: str,
    platform: str,
    question: str,
    context_row: dict | None = None,
) -> dict:
    """Invoke the data analysis graph and return a structured result dict.

    Args:
        sku_id: The SKU identifier to analyze.
        platform: The platform to analyze.
        question: The natural language question or analysis request.
        context_row: Optional current data row dict to include as context.

    Returns:
        A dict with keys: answer, root_cause, key_evidence, confidence,
        recommended_levers, metrics.
    """
    thread_id = str(uuid.uuid4())

    # Build context-enriched question
    if context_row:
        context_str = json.dumps(context_row, indent=2, default=str)
        question_with_context = (
            f"Current context row for {sku_id} on {platform}:\n{context_str}\n\n"
            f"Question: {question}"
        )
    else:
        question_with_context = (
            f"Analyzing SKU: {sku_id} on platform: {platform}\n\nQuestion: {question}"
        )

    initial_state: DataAnalysisState = {
        "messages": [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=question_with_context),
        ],
        "sku_id": sku_id,
        "platform": platform,
        "question": question,
        "context_row": context_row or {},
        # Output fields — start empty
        "root_cause": "",
        "key_evidence": [],
        "confidence": "",
        "recommended_levers": [],
        "query_answer": "",
        "metrics_table": {},
        "time_range": "",
    }

    logger.start(AGENT_ANALYSIS, f"{sku_id}/{platform} — {question}", depth=1)
    logger.step(f"query: {question}", depth=2)

    graph = build_graph()
    config = {"configurable": {"thread_id": thread_id}}

    try:
        result_state = graph.invoke(initial_state, config=config)
    except Exception as exc:
        logger.error(AGENT_ANALYSIS, f"graph.invoke failed: {exc}", depth=1)
        return {
            "answer": f"error: {exc}",
            "root_cause": "",
            "key_evidence": [],
            "confidence": "",
            "recommended_levers": [],
            "metrics": {},
        }

    # Find the last AIMessage for the final answer
    last_ai_content = ""
    for msg in reversed(result_state["messages"]):
        if isinstance(msg, AIMessage):
            last_ai_content = msg.content if isinstance(msg.content, str) else str(msg.content)
            break

    answer_preview = last_ai_content[:120].replace("\n", " ")
    logger.done(AGENT_ANALYSIS, f"{sku_id}/{platform} — {answer_preview}", depth=1)

    return {
        "answer": last_ai_content,
        "root_cause": "",
        "key_evidence": [],
        "confidence": "",
        "recommended_levers": [],
        "metrics": {},
    }
