"""platform_apis/ad_spend_api.py — AdSpendAPI class + module-level singleton.

Mock Ad Spend API. Maintains in-memory campaign state (budget, status,
buy-box status) per SKU-platform.
"""

import threading
from datetime import datetime, timezone

from config import PLATFORMS, SKU_IDS, SKU_PLATFORM_CONFIG


class AdSpendAPI:
    """In-memory mock ad spend / campaign management API."""

    def __init__(self) -> None:
        self._campaigns: dict[tuple[str, str], dict] = {
            (sku_id, platform): {
                "budget": SKU_PLATFORM_CONFIG[(sku_id, platform)]["ad_budget_init"],
                "status": "active",
                "buy_box_status": True,
            }
            for sku_id in SKU_IDS
            for platform in PLATFORMS
        }
        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    # Mutating methods
    # ------------------------------------------------------------------

    def set_daily_budget(self, sku_id: str, platform: str, budget: float) -> dict:
        """Set the daily ad budget for a campaign.

        Setting budget > 0 also activates the campaign if it was paused.

        Returns:
            dict with keys: success, old_budget, new_budget, timestamp.
        """
        key = (sku_id, platform)
        timestamp = datetime.now(tz=timezone.utc).isoformat()

        with self._lock:
            old_budget = self._campaigns[key]["budget"]
            self._campaigns[key]["budget"] = budget
            if budget > 0:
                self._campaigns[key]["status"] = "active"
            return {
                "success": True,
                "old_budget": old_budget,
                "new_budget": budget,
                "timestamp": timestamp,
            }

    def pause_campaign(self, sku_id: str, platform: str) -> dict:
        """Pause a campaign — sets status to 'paused' and budget to 0.

        Returns:
            dict with keys: success, sku_id, platform, status, timestamp.
        """
        key = (sku_id, platform)
        timestamp = datetime.now(tz=timezone.utc).isoformat()

        with self._lock:
            self._campaigns[key]["status"] = "paused"
            self._campaigns[key]["budget"] = 0.0
            return {
                "success": True,
                "sku_id": sku_id,
                "platform": platform,
                "status": "paused",
                "timestamp": timestamp,
            }

    def scale_campaign(self, sku_id: str, platform: str, multiplier: float) -> dict:
        """Multiply the current budget by *multiplier* (clamped to > 0).

        Returns:
            dict with keys: success, old_budget, new_budget, multiplier, timestamp.
        """
        key = (sku_id, platform)
        timestamp = datetime.now(tz=timezone.utc).isoformat()
        multiplier = max(multiplier, 1e-9)  # clamp: must be > 0

        with self._lock:
            old_budget = self._campaigns[key]["budget"]
            new_budget = old_budget * multiplier
            self._campaigns[key]["budget"] = new_budget
            if new_budget > 0:
                self._campaigns[key]["status"] = "active"
            return {
                "success": True,
                "old_budget": old_budget,
                "new_budget": new_budget,
                "multiplier": multiplier,
                "timestamp": timestamp,
            }

    # ------------------------------------------------------------------
    # Read-only method
    # ------------------------------------------------------------------

    def get_campaign_status(self, sku_id: str, platform: str) -> dict:
        """Return the current campaign state for a SKU-platform pair."""
        key = (sku_id, platform)

        with self._lock:
            state = self._campaigns[key]
            return {
                "sku_id": sku_id,
                "platform": platform,
                "budget": state["budget"],
                "status": state["status"],
                "buy_box_status": state["buy_box_status"],
                "timestamp": datetime.now(tz=timezone.utc).isoformat(),
            }


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------

ad_spend_api = AdSpendAPI()
