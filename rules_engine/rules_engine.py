"""rules_engine/rules_engine.py — RulesEngine class.

Evaluates every generated row against all rules on each tick.
Fires hard rules directly via API calls.
Packages ambiguous rule triggers into a queue for Brain Agent processing.
"""

import queue

from config import AMBIGUOUS_RULES, HARD_RULES
from utils.logger import logger


class RulesEngine:
    """Evaluates data rows against hard and ambiguous rules."""

    def __init__(self, repricing_api, ad_spend_api, ambiguous_queue: queue.Queue) -> None:
        self._repricing_api = repricing_api
        self._ad_spend_api = ad_spend_api
        self._ambiguous_queue = ambiguous_queue

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    def evaluate(self, row: dict) -> None:
        """Evaluate one row against all rules.

        Hard rules: first match fires and exits hard-rule evaluation for this row.
        Ambiguous rules: first match is placed in the queue (one trigger per row).
        """
        # --- Hard rules (first match wins) ---
        for rule in HARD_RULES:
            if rule["condition"](row):
                self._fire_hard_rule(rule, row)
                break  # stop after first hard-rule match

        # --- Ambiguous rules (first match queued) ---
        for rule in AMBIGUOUS_RULES:
            if rule["condition"](row):
                trigger = {
                    "mode": "rules",
                    "sku_id": row["sku_id"],
                    "platform": row["platform"],
                    "row_data": row,
                    "rule_id": rule["id"],
                    "rule_description": rule["description"],
                }
                self._ambiguous_queue.put(trigger)
                logger.rule(
                    event="QUEUED",
                    rule_id=rule["id"],
                    sku_id=row["sku_id"],
                    platform=row["platform"],
                    detail=rule["description"],
                )
                break  # one trigger per row per tick

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _fire_hard_rule(self, rule: dict, row: dict) -> None:
        """Execute a hard rule's action directly via the injected API."""
        sku_id: str = row["sku_id"]
        platform: str = row["platform"]
        action_type: str = rule["action_type"]
        action_params: dict = rule["action_params"](row)

        if action_type == "reprice":
            result = self._repricing_api.set_price(
                sku_id, platform, action_params["new_price"]
            )
        elif action_type == "pause_campaign":
            result = self._ad_spend_api.pause_campaign(sku_id, platform)
        else:
            result = {"success": False, "error": f"Unknown action_type: {action_type}"}

        logger.rule(
            event="FIRED",
            rule_id=rule["id"],
            sku_id=sku_id,
            platform=platform,
            detail=f"{action_type} → success={result.get('success')}",
        )
