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

    def evaluate(self, row: dict) -> dict:
        """Evaluate one row against all rules. Returns a result dict.

        Hard rules: first match fires immediately.
        Ambiguous rules: first match is placed in the queue (one per row per tick).

        Returns:
            {
                "sku_id": str,
                "platform": str,
                "hr": {"rule_id", "action_type", "success"} | None,
                "ar": {"rule_id", "rule_description"} | None,
            }
        """
        result: dict = {
            "sku_id": row["sku_id"],
            "platform": row["platform"],
            "hr": None,
            "ar": None,
        }

        # --- Hard rules (first match wins) ---
        for rule in HARD_RULES:
            if rule["condition"](row):
                hr_result = self._fire_hard_rule(rule, row)
                result["hr"] = hr_result
                break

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
                result["ar"] = {
                    "rule_id": rule["id"],
                    "rule_description": rule["description"],
                }
                break

        return result

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _fire_hard_rule(self, rule: dict, row: dict) -> dict:
        """Execute a hard rule's action directly via the injected API.

        Returns a result dict with rule_id, action_type, and success flag.
        """
        sku_id: str = row["sku_id"]
        platform: str = row["platform"]
        action_type: str = rule["action_type"]
        action_params: dict = rule["action_params"](row)

        if action_type == "reprice":
            api_result = self._repricing_api.set_price(
                sku_id, platform, action_params["new_price"]
            )
        elif action_type == "pause_campaign":
            api_result = self._ad_spend_api.pause_campaign(sku_id, platform)
        else:
            api_result = {"success": False, "error": f"Unknown action_type: {action_type}"}

        return {
            "rule_id": rule["id"],
            "action_type": action_type,
            "action_params": action_params,
            "success": api_result.get("success", False),
        }
