"""agents/approval_agent.py — Human-in-the-loop approval gate.

Displays the proposed plan and waits for manager input via stdin.
Approval is decided by simple keyword matching — no LLM needed here.
"""

from config import MAX_APPROVAL_CYCLES
from utils.logger import logger, AGENT_APPROVAL


_APPROVE_KEYWORDS = {"approve", "approved", "yes", "y", "ok", "looks good", "go ahead", "confirm"}


def run_approval(
    plan: str,
    reasoning: str,
    evidence: list[str],
    proposed_actions: str,
    thread_id: str,
) -> dict:
    """Show the plan to the manager and collect approve/reject via stdin.

    Returns:
        {"approved": bool, "revision_reason": str}
    """
    logger.approval_box(
        plan=plan,
        reasoning=reasoning,
        evidence=", ".join(evidence),
        actions=proposed_actions,
    )

    for attempt in range(1, MAX_APPROVAL_CYCLES + 1):
        response = logger.approval_prompt(attempt, MAX_APPROVAL_CYCLES).strip()
        if any(kw in response.lower() for kw in _APPROVE_KEYWORDS):
            logger.done(AGENT_APPROVAL, "approved", depth=1)
            return {"approved": True, "revision_reason": ""}
        else:
            reason = response or "rejected without reason"
            logger.error(AGENT_APPROVAL, f'rejected — "{reason}"', depth=1)
            return {"approved": False, "revision_reason": reason}

    logger.error(AGENT_APPROVAL, "max approval attempts reached — escalating", depth=1)
    return {"approved": False, "revision_reason": "max approval attempts reached"}
