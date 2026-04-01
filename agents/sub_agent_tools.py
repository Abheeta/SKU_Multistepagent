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
    import json
    context = {}
    if context_row:
        try:
            context = json.loads(context_row)
        except Exception:
            pass
    result = run(sku_id, platform, question, context)
    return json.dumps(result)


@tool
def run_repricing(sku_id: str, platform: str, instruction: str, current_data: str = "") -> str:
    """Run the Repricing Agent to execute a pricing instruction.

    Args:
        sku_id: The SKU identifier.
        platform: The platform identifier.
        instruction: Natural language instruction (e.g. 'reduce price by 5%').
        current_data: Optional JSON string of current SKU data for context.

    Returns:
        A JSON string with {action_taken, old_price, new_price, success, notes}.
    """
    from agents.repricing_agent import run
    import json
    data = {}
    if current_data:
        try:
            data = json.loads(current_data)
        except Exception:
            pass
    result = run(sku_id, platform, instruction, data)
    return json.dumps(result)


@tool
def run_ad_spend(sku_id: str, platform: str, instruction: str, current_data: str = "") -> str:
    """Run the Ad Spend Agent to execute a campaign budget instruction.

    Args:
        sku_id: The SKU identifier.
        platform: The platform identifier.
        instruction: Natural language instruction (e.g. 'pause the campaign').
        current_data: Optional JSON string of current SKU data for context.

    Returns:
        A JSON string with {action_taken, old_budget, new_budget, success, notes}.
    """
    from agents.ad_spend_agent import run
    import json
    data = {}
    if current_data:
        try:
            data = json.loads(current_data)
        except Exception:
            pass
    result = run(sku_id, platform, instruction, data)
    return json.dumps(result)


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
    import uuid, json

    thread_id = str(uuid.uuid4())

    # Parse proposed_actions from JSON string
    actions = []
    if proposed_actions:
        try:
            actions = json.loads(proposed_actions)
        except Exception:
            actions = [{"type": "unknown", "instruction": proposed_actions}]

    # Parse evidence into a list
    evidence_list = [e.strip() for e in evidence.replace("|", ",").split(",") if e.strip()]

    result = run_approval(
        plan=plan,
        reasoning=reasoning,
        evidence=evidence_list,
        proposed_actions=actions,
        thread_id=thread_id,
    )
    return json.dumps(result)


BRAIN_AGENT_TOOLS = [run_data_analysis, run_repricing, run_ad_spend, request_approval]
