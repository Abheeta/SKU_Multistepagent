"""agents/approval_agent.py — Human-in-the-loop approval gate.

The AR worker thread calls run_approval(), which stores a _PendingApproval
object and blocks on its internal Event. The main thread's routing loop
discovers it via get_pending(), displays the approval box + prompt, and
delivers the typed response via provide_response() — which sets the Event
and unblocks the AR worker. This keeps all input() calls on the main thread.
"""

import threading
from dataclasses import dataclass, field

from config import MAX_APPROVAL_CYCLES
from utils.logger import AGENT_APPROVAL, logger

_APPROVE_KEYWORDS = {"approve", "approved", "yes", "y", "ok", "looks good", "go ahead", "confirm"}


@dataclass
class _PendingApproval:
    plan: str
    reasoning: str
    evidence: str        # pre-joined for display
    actions: str
    attempt: int
    max_attempts: int
    _response: str = field(default="", repr=False)
    _done: threading.Event = field(default_factory=threading.Event, repr=False)


_slot_lock = threading.Lock()
_slot: "_PendingApproval | None" = None


def get_pending() -> "_PendingApproval | None":
    """Return the current pending approval request, or None."""
    with _slot_lock:
        return _slot


def provide_response(text: str) -> None:
    """Called by the main thread to deliver the manager's typed response."""
    with _slot_lock:
        if _slot is not None:
            _slot._response = text
            _slot._done.set()


def run_approval(
    plan: str,
    reasoning: str,
    evidence: list[str],
    proposed_actions: str,
    thread_id: str,
    attempt: int = 1,
) -> dict:
    """Block until the main thread delivers an approval response.

    Returns:
        {"approved": bool, "revision_reason": str}
    """
    global _slot

    if attempt > MAX_APPROVAL_CYCLES:
        logger.error(AGENT_APPROVAL, "max approval attempts reached — escalating", depth=1)
        return {
            "approved": False,
            "revision_reason": "max approval attempts reached — do not execute the action, stop now",
        }

    req = _PendingApproval(
        plan=plan,
        reasoning=reasoning,
        evidence=", ".join(evidence),
        actions=proposed_actions,
        attempt=attempt,
        max_attempts=MAX_APPROVAL_CYCLES,
    )

    with _slot_lock:
        _slot = req

    # Block until the main thread calls provide_response().
    req._done.wait()

    with _slot_lock:
        _slot = None

    response = req._response.strip()
    if any(kw in response.lower() for kw in _APPROVE_KEYWORDS):
        logger.done(AGENT_APPROVAL, "approved", depth=1)
        return {"approved": True, "revision_reason": ""}
    else:
        reason = response or "rejected without reason"
        logger.error(AGENT_APPROVAL, f'rejected — "{reason}"', depth=1)
        return {"approved": False, "revision_reason": reason}
