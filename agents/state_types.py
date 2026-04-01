"""agents/state_types.py — All TypedDicts for agent states and SKURow schema.

No project files are imported here — only langchain-core and stdlib — so this
module can be safely imported by every agent without circular import risk.
"""

import operator
from typing import Annotated, Any

from langchain_core.messages import BaseMessage
from typing_extensions import TypedDict


# ---------------------------------------------------------------------------
# Data row schema (mirrors DataSimulator._generate_row output)
# ---------------------------------------------------------------------------

class SKURow(TypedDict):
    sku_id: str
    platform: str
    timestamp: str
    landed_cost: float
    map_price: float
    listing_price: float
    net_realized_price: float
    platform_fees: float
    ad_spend_per_sku: float
    buy_box_status: bool
    pre_ad_contribution_margin: float
    contribution_margin: float
    sales_velocity: float
    competitor_price: float
    roas: float
    true_roas: float
    velocity_drop_pct: float


# ---------------------------------------------------------------------------
# Brain Agent action proposal
# ---------------------------------------------------------------------------

class ProposedAction(TypedDict):
    type: str        # "reprice" | "adspend"
    instruction: str  # natural language action description


# ---------------------------------------------------------------------------
# Sub-agent state TypedDicts
# All use Annotated[list[BaseMessage], operator.add] so LangGraph can merge
# message lists across nodes without overwriting prior messages.
# ---------------------------------------------------------------------------

class DataAnalysisState(TypedDict):
    messages: Annotated[list[BaseMessage], operator.add]
    sku_id: str
    platform: str
    question: str
    context_row: dict[str, Any]
    # Outputs populated by the LLM
    root_cause: str
    key_evidence: list[str]
    confidence: str
    recommended_levers: list[str]
    query_answer: str
    metrics_table: dict[str, Any]
    time_range: str


class RepricingAgentState(TypedDict):
    messages: Annotated[list[BaseMessage], operator.add]
    sku_id: str
    platform: str
    instruction: str
    current_data: dict[str, Any]
    # Outputs
    action_taken: str
    old_price: float
    new_price: float
    success: bool
    notes: str


class AdSpendAgentState(TypedDict):
    messages: Annotated[list[BaseMessage], operator.add]
    sku_id: str
    platform: str
    instruction: str
    current_data: dict[str, Any]
    # Outputs
    action_taken: str
    old_budget: float
    new_budget: float
    success: bool
    notes: str


class ApprovalState(TypedDict):
    messages: Annotated[list[BaseMessage], operator.add]
    plan: str
    reasoning: str
    evidence: list[str]
    proposed_actions: list[ProposedAction]
    approved: bool
    revision_reason: str


class BrainAgentState(TypedDict):
    messages: Annotated[list[BaseMessage], operator.add]
    # Trigger fields (set from the incoming trigger dict)
    mode: str                          # "rules" | "manager"
    sku_id: str
    platform: str
    row_data: dict[str, Any]
    rule_id: str
    rule_description: str
    natural_language_query: str
    # Internal state
    request_type: str                  # "rules" | "informational" | "action" | "unknown"
    analysis_result: dict[str, Any]
    current_plan: str
    current_reasoning: str
    current_evidence: list[str]
    current_actions: list[ProposedAction]
    approval_cycles: int
    execution_results: list[dict[str, Any]]
    final_output: str
