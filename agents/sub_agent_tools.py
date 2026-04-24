import json
import uuid
from langchain_core.tools import tool
from utils.logger import AGENT_ADSPEND, AGENT_REPRICE, logger

# Tracks how many times request_approval has been called in the current brain-agent run.
_approval_attempt = 0


def reset_approval_counter() -> None:
    global _approval_attempt
    _approval_attempt = 0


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
    logger.step(
        f"get_price  {sku_id}/{platform}  "
        f"current=${result['current_price']:.2f}  MAP=${result['map_price']:.2f}",
        depth=2,
    )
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
    logger.start(AGENT_REPRICE, f"set_price  {sku_id}/{platform}  →  ${new_price:.2f}", depth=1)
    result = repricing_api.set_price(sku_id, platform, new_price)
    if result["success"]:
        delta = result["new_price"] - result["old_price"]
        direction = "▲" if delta > 0 else "▼" if delta < 0 else "="
        logger.step(
            f"${result['old_price']:.2f}  {direction}  ${result['new_price']:.2f}  "
            f"(Δ {delta:+.2f})",
            depth=2,
        )
        logger.done(AGENT_REPRICE, f"{sku_id}/{platform}  repriced to ${result['new_price']:.2f}", depth=1)
    else:
        logger.error(
            AGENT_REPRICE,
            f"{sku_id}/{platform}  rejected — {result.get('rejection_reason', 'unknown')}",
            depth=1,
        )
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
    logger.step(
        f"get_campaign  {sku_id}/{platform}  "
        f"budget=${result['budget']:.2f}  status={result['status']}  "
        f"buy_box={'yes' if result['buy_box_status'] else 'no'}",
        depth=2,
    )
    return json.dumps(result)


@tool
def set_daily_budget(sku_id: str, platform: str, budget: float) -> str:
    """Set the daily ad budget for a SKU-platform campaign.

    Setting budget > 0 automatically activates the campaign.

    Returns:
        JSON string with {success, old_budget, new_budget, timestamp}.
    """
    from platform_apis.ad_spend_api import ad_spend_api
    logger.start(AGENT_ADSPEND, f"set_budget  {sku_id}/{platform}  →  ${budget:.2f}/day", depth=1)
    result = ad_spend_api.set_daily_budget(sku_id, platform, budget)
    delta = result["new_budget"] - result["old_budget"]
    direction = "▲" if delta > 0 else "▼" if delta < 0 else "="
    logger.step(
        f"${result['old_budget']:.2f}  {direction}  ${result['new_budget']:.2f}/day  "
        f"(Δ {delta:+.2f})",
        depth=2,
    )
    logger.done(AGENT_ADSPEND, f"{sku_id}/{platform}  budget set to ${result['new_budget']:.2f}/day", depth=1)
    return json.dumps(result)


@tool
def pause_campaign(sku_id: str, platform: str) -> str:
    """Pause the ad campaign for a SKU-platform pair (sets budget to 0).

    Returns:
        JSON string with {success, sku_id, platform, status, timestamp}.
    """
    from platform_apis.ad_spend_api import ad_spend_api
    logger.start(AGENT_ADSPEND, f"pause_campaign  {sku_id}/{platform}", depth=1)
    result = ad_spend_api.pause_campaign(sku_id, platform)
    if result["success"]:
        logger.step(f"status → paused  budget → $0.00", depth=2)
        logger.done(AGENT_ADSPEND, f"{sku_id}/{platform}  campaign paused", depth=1)
    else:
        logger.error(AGENT_ADSPEND, f"{sku_id}/{platform}  pause failed", depth=1)
    return json.dumps(result)


@tool
def scale_campaign(sku_id: str, platform: str, multiplier: float) -> str:
    """Scale the current ad budget by a multiplier (e.g. 1.5 = +50%, 0.8 = -20%).

    Multiplier is clamped above 0.

    Returns:
        JSON string with {success, old_budget, new_budget, multiplier, timestamp}.
    """
    from platform_apis.ad_spend_api import ad_spend_api
    logger.start(AGENT_ADSPEND, f"scale_campaign  {sku_id}/{platform}  ×{multiplier:.2f}", depth=1)
    result = ad_spend_api.scale_campaign(sku_id, platform, multiplier)
    delta = result["new_budget"] - result["old_budget"]
    direction = "▲" if delta > 0 else "▼" if delta < 0 else "="
    pct = (multiplier - 1) * 100
    logger.step(
        f"${result['old_budget']:.2f}  ×{result['multiplier']:.2f}  {direction}  "
        f"${result['new_budget']:.2f}/day  ({pct:+.0f}%)",
        depth=2,
    )
    logger.done(AGENT_ADSPEND, f"{sku_id}/{platform}  budget scaled to ${result['new_budget']:.2f}/day", depth=1)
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
        proposed_actions: Plain text description of what actions will be taken if approved
            (e.g. "Reprice SKU-C to $16.95 on platform_b").

    Returns:
        A JSON string with {approved: bool, revision_reason: str}.
    """
    global _approval_attempt
    from agents.approval_agent import run_approval
    from config import MAX_APPROVAL_CYCLES

    _approval_attempt += 1
    thread_id = str(uuid.uuid4())
    evidence_list = [e.strip() for e in evidence.replace("|", ",").split(",") if e.strip()]

    result = run_approval(
        plan=plan,
        reasoning=reasoning,
        evidence=evidence_list,
        proposed_actions=proposed_actions,
        thread_id=thread_id,
        attempt=_approval_attempt,
    )

    # When the limit is hit, override the reason so the LLM knows to stop
    # and — crucially — NOT execute any actions.
    if _approval_attempt >= MAX_APPROVAL_CYCLES and not result["approved"]:
        result["revision_reason"] = (
            "max approval attempts reached — do not retry, do not execute the action"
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
