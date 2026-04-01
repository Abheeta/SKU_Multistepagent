import json
import uuid
from langchain_core.tools import tool


@tool
def run_data_analysis(sku_id: str, platform: str, question: str, context_row: str = "") -> str:
    """Run the Data Analysis Agent to answer a question about a SKU-platform pair.

    Args:
        sku_id: The SKU identifier (e.g. 'SKU-A') or 'ALL'.
        platform: The platform identifier (e.g. 'platform_a') or 'ALL'.
        question: The analytical question to answer.
        context_row: Optional JSON string of the current data row for context.

    Returns:
        A string containing the analysis result.
    """
    from agents.data_analysis_agent import run
    context = {}
    if context_row:
        try:
            context = json.loads(context_row)
        except Exception:
            pass
    result = run(sku_id, platform, question, context)
    return json.dumps(result)


# ---------------------------------------------------------------------------
# Repricing tools — call the API directly (no sub-agent LLM loop)
# ---------------------------------------------------------------------------

@tool
def get_current_price(sku_id: str, platform: str) -> str:
    """Get the current listing price and MAP for a SKU-platform pair.

    Returns:
        JSON string with {sku_id, platform, current_price, map_price, timestamp}.
    """
    from platform_apis.repricing_api import repricing_api
    result = repricing_api.get_current_price(sku_id, platform)
    return json.dumps(result)


@tool
def set_price(sku_id: str, platform: str, new_price: float) -> str:
    """Set a new listing price for a SKU-platform pair.

    The API will reject any price below the MAP (minimum advertised price).

    Args:
        sku_id: The SKU identifier.
        platform: The platform identifier.
        new_price: The new listing price in USD.

    Returns:
        JSON string with {success, old_price, new_price, timestamp, rejection_reason}.
    """
    from platform_apis.repricing_api import repricing_api
    result = repricing_api.set_price(sku_id, platform, new_price)
    return json.dumps(result)


# ---------------------------------------------------------------------------
# Ad spend tools — call the API directly (no sub-agent LLM loop)
# ---------------------------------------------------------------------------

@tool
def get_campaign_status(sku_id: str, platform: str) -> str:
    """Get the current campaign status and budget for a SKU-platform pair.

    Returns:
        JSON string with {sku_id, platform, budget, status, buy_box_status, timestamp}.
    """
    from platform_apis.ad_spend_api import ad_spend_api
    result = ad_spend_api.get_campaign_status(sku_id, platform)
    return json.dumps(result)


@tool
def set_daily_budget(sku_id: str, platform: str, budget: float) -> str:
    """Set the daily ad budget for a SKU-platform campaign.

    Setting budget > 0 automatically activates the campaign.

    Returns:
        JSON string with {success, old_budget, new_budget, timestamp}.
    """
    from platform_apis.ad_spend_api import ad_spend_api
    result = ad_spend_api.set_daily_budget(sku_id, platform, budget)
    return json.dumps(result)


@tool
def pause_campaign(sku_id: str, platform: str) -> str:
    """Pause the ad campaign for a SKU-platform pair (sets budget to 0).

    Returns:
        JSON string with {success, sku_id, platform, status, timestamp}.
    """
    from platform_apis.ad_spend_api import ad_spend_api
    result = ad_spend_api.pause_campaign(sku_id, platform)
    return json.dumps(result)


@tool
def scale_campaign(sku_id: str, platform: str, multiplier: float) -> str:
    """Scale the current ad budget by a multiplier (e.g. 1.5 = +50%, 0.8 = -20%).

    Multiplier is clamped above 0.

    Returns:
        JSON string with {success, old_budget, new_budget, multiplier, timestamp}.
    """
    from platform_apis.ad_spend_api import ad_spend_api
    result = ad_spend_api.scale_campaign(sku_id, platform, multiplier)
    return json.dumps(result)


# ---------------------------------------------------------------------------
# Approval tool
# ---------------------------------------------------------------------------

@tool
def request_approval(plan: str, reasoning: str, evidence: str, proposed_actions: str) -> str:
    """Request human-in-the-loop manager approval for a proposed action plan.

    Args:
        plan: A brief description of the proposed plan.
        reasoning: Why this plan is recommended.
        evidence: Key data evidence supporting the plan (pipe-separated or comma-separated string).
        proposed_actions: JSON array string of proposed actions, each with 'type' and 'instruction'.

    Returns:
        A JSON string with {approved: bool, revision_reason: str}.
    """
    from agents.approval_agent import run_approval

    thread_id = str(uuid.uuid4())

    actions = []
    if proposed_actions:
        try:
            actions = json.loads(proposed_actions)
        except Exception:
            actions = [{"type": "unknown", "instruction": proposed_actions}]

    evidence_list = [e.strip() for e in evidence.replace("|", ",").split(",") if e.strip()]

    result = run_approval(
        plan=plan,
        reasoning=reasoning,
        evidence=evidence_list,
        proposed_actions=actions,
        thread_id=thread_id,
    )
    return json.dumps(result)


BRAIN_AGENT_TOOLS = [
    run_data_analysis,
    get_current_price,
    set_price,
    get_campaign_status,
    set_daily_budget,
    pause_campaign,
    scale_campaign,
    request_approval,
]
