"""platform_apis/repricing_api.py — RepricingAPI class + module-level singleton.

Mock Repricing API. Maintains in-memory current prices per SKU-platform.
Hard guardrail: rejects any price set below MAP.
"""

import threading
from datetime import datetime, timezone

from config import PLATFORMS, SKU_IDS, SKU_PLATFORM_CONFIG


class RepricingAPI:
    """In-memory mock repricing API with MAP enforcement."""

    def __init__(self) -> None:
        self._prices: dict[tuple[str, str], float] = {
            (sku_id, platform): SKU_PLATFORM_CONFIG[(sku_id, platform)]["listing_price_init"]
            for sku_id in SKU_IDS
            for platform in PLATFORMS
        }
        self._lock = threading.Lock()

    def set_price(self, sku_id: str, platform: str, new_price: float) -> dict:
        """Set a new listing price, rejecting anything below MAP.

        Returns:
            dict with keys: success, old_price, new_price, timestamp,
            rejection_reason (present only on failure).
        """
        key = (sku_id, platform)
        map_price: float = SKU_PLATFORM_CONFIG[key]["map_price"]
        timestamp = datetime.now(tz=timezone.utc).isoformat()

        with self._lock:
            old_price = self._prices[key]

            if new_price < map_price:
                return {
                    "success": False,
                    "old_price": old_price,
                    "new_price": new_price,
                    "timestamp": timestamp,
                    "rejection_reason": (
                        f"Proposed price ${new_price:.2f} is below MAP ${map_price:.2f} "
                        f"for {sku_id}/{platform}. Price unchanged."
                    ),
                }

            self._prices[key] = new_price
            return {
                "success": True,
                "old_price": old_price,
                "new_price": new_price,
                "timestamp": timestamp,
            }

    def get_current_price(self, sku_id: str, platform: str) -> dict:
        """Return current listing price and MAP for a SKU-platform pair."""
        key = (sku_id, platform)
        map_price: float = SKU_PLATFORM_CONFIG[key]["map_price"]

        with self._lock:
            current_price = self._prices[key]

        return {
            "sku_id": sku_id,
            "platform": platform,
            "current_price": current_price,
            "map_price": map_price,
            "timestamp": datetime.now(tz=timezone.utc).isoformat(),
        }


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------

repricing_api = RepricingAPI()
