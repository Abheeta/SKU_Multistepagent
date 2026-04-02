"""simulator/data_simulator.py — DataSimulator class + module-level singleton.

Generates synthetic per-tick SKU margin data, stores rolling history in bounded
deques, and exposes thread-safe accessors for agent tool use and tick processing.
"""

import random
import threading
import time
from collections import deque
from datetime import datetime, timezone

from config import (
    HISTORY_BUFFER_SIZE,
    PLATFORMS,
    SKU_IDS,
    SKU_PLATFORM_CONFIG,
    TICK_INTERVAL_SECONDS,
)


class DataSimulator:
    """Generates synthetic SKU-platform data rows on a background daemon thread."""

    def __init__(self) -> None:
        self._buffers: dict[tuple[str, str], deque] = {
            (sku_id, platform): deque(maxlen=HISTORY_BUFFER_SIZE)
            for sku_id in SKU_IDS
            for platform in PLATFORMS
        }
        self._lock = threading.Lock()
        self._running = False
        self._thread: threading.Thread | None = None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self, seed_rows: int = 50) -> None:
        """Seed initial rows per SKU-platform pair, then launch the generation loop."""
        for sku_id in SKU_IDS:
            for platform in PLATFORMS:
                for _ in range(seed_rows):
                    row = self._generate_row(sku_id, platform)
                    self._buffers[(sku_id, platform)].append(row)

        self._running = True
        self._thread = threading.Thread(target=self._run_loop, daemon=True, name="DataSimulator")
        self._thread.start()

    def stop(self) -> None:
        """Signal the generation loop to exit on its next sleep cycle."""
        self._running = False

    # ------------------------------------------------------------------
    # Internal generation loop
    # ------------------------------------------------------------------

    def _run_loop(self) -> None:
        while self._running:
            time.sleep(TICK_INTERVAL_SECONDS)
            for sku_id in SKU_IDS:
                for platform in PLATFORMS:
                    row = self._generate_row(sku_id, platform)
                    with self._lock:
                        self._buffers[(sku_id, platform)].append(row)

    def _generate_row(self, sku_id: str, platform: str) -> dict:
        cfg = SKU_PLATFORM_CONFIG[(sku_id, platform)]

        landed_cost: float = cfg["landed_cost"]
        map_price: float = cfg["map_price"]

        # Gaussian noise around baselines
        listing_price = max(
            map_price,
            random.gauss(cfg["listing_price_init"], cfg["listing_price_init"] * 0.02),
        )
        sales_velocity = max(
            0.0,
            random.gauss(cfg["sales_velocity_mean"], cfg["sales_velocity_mean"] * 0.10),
        )
        competitor_price = max(
            0.01,
            random.gauss(cfg["competitor_price_mean"], cfg["competitor_price_mean"] * 0.03),
        )

        # Ad spend: total daily budget with Gaussian noise (±15 %)
        total_ad_budget = max(
            0.0,
            random.gauss(cfg["ad_budget_init"], cfg["ad_budget_init"] * 0.15),
        )

        # Per-unit ad cost = total budget / units sold this tick (guard div-by-zero)
        ad_spend_per_sku = (total_ad_budget / sales_velocity) if sales_velocity > 0 else 0.0

        # Platform fees: ~12 % of listing price with small noise
        platform_fees = listing_price * random.gauss(0.12, 0.005)

        # Net realized price: listing price minus a small markdown noise (0–2 %)
        net_realized_price = listing_price * random.gauss(0.99, 0.005)
        net_realized_price = max(0.0, net_realized_price)

        # Buy-box status: True when our listing is at or below competitor price
        buy_box_status: bool = listing_price <= competitor_price

        # Derived margin fields
        pre_ad_contribution_margin = net_realized_price - landed_cost - platform_fees
        contribution_margin = pre_ad_contribution_margin - ad_spend_per_sku

        # ROAS = revenue / ad_spend; guard div-by-zero
        if ad_spend_per_sku > 0:
            roas = (net_realized_price * sales_velocity) / ad_spend_per_sku
            true_roas = (contribution_margin * sales_velocity) / ad_spend_per_sku
        else:
            roas = float("inf")
            true_roas = float("inf")

        # Velocity drop vs mean of last 10 rows — read buffer *before* appending
        velocity_drop_pct = self._compute_velocity_drop(sku_id, platform, sales_velocity)

        return {
            "sku_id": sku_id,
            "platform": platform,
            "timestamp": datetime.now(tz=timezone.utc).isoformat(),
            "landed_cost": round(landed_cost, 4),
            "map_price": round(map_price, 4),
            "listing_price": round(listing_price, 4),
            "net_realized_price": round(net_realized_price, 4),
            "platform_fees": round(platform_fees, 4),
            "ad_spend_per_sku": round(ad_spend_per_sku, 4),
            "buy_box_status": buy_box_status,
            "pre_ad_contribution_margin": round(pre_ad_contribution_margin, 4),
            "contribution_margin": round(contribution_margin, 4),
            "sales_velocity": round(sales_velocity, 4),
            "competitor_price": round(competitor_price, 4),
            "roas": round(roas, 4) if roas != float("inf") else roas,
            "true_roas": round(true_roas, 4) if true_roas != float("inf") else true_roas,
            "velocity_drop_pct": round(velocity_drop_pct, 4),
        }

    def _compute_velocity_drop(
        self, sku_id: str, platform: str, current_velocity: float
    ) -> float:
        """Return max(0, (mean_last_10_velocity - current) / mean_last_10_velocity).

        Reads the buffer *without* acquiring the lock because this is always called
        from _run_loop (same thread) before the new row is appended.
        """
        buf = self._buffers[(sku_id, platform)]
        if len(buf) < 10:
            return 0.0
        last_10 = [row["sales_velocity"] for row in list(buf)[-10:]]
        mean_last_10 = sum(last_10) / len(last_10)
        if mean_last_10 == 0:
            return 0.0
        drop = (mean_last_10 - current_velocity) / mean_last_10
        return max(0.0, drop)

    # ------------------------------------------------------------------
    # Public accessors
    # ------------------------------------------------------------------

    def get_history(
        self,
        sku_id: str | None,
        platform: str | None,
        n: int | str | None = None,
    ) -> list[dict]:
        """Return the last *n* rows for a SKU-platform pair.

        Pass ``"ALL"`` for *sku_id* or *platform* to merge across all values.
        Pass ``"ALL"`` or ``None`` for *n* to return all stored rows.
        """
        if n is None or n == "ALL":
            effective_n = None
        else:
            effective_n = int(n)

        with self._lock:
            if sku_id == "ALL" or platform == "ALL":
                keys = [
                    (s, p)
                    for s in (SKU_IDS if sku_id == "ALL" else [sku_id])
                    for p in (PLATFORMS if platform == "ALL" else [platform])
                ]
                rows: list[dict] = []
                for key in keys:
                    rows.extend(list(self._buffers[key]))
                rows.sort(key=lambda r: r["timestamp"])
            else:
                rows = list(self._buffers[(sku_id, platform)])

        if effective_n is not None:
            rows = rows[-effective_n:]
        return rows

    def get_latest(self, sku_id: str, platform: str) -> dict | None:
        """Return the single most recent row for a key, or None if empty."""
        with self._lock:
            buf = self._buffers[(sku_id, platform)]
            if not buf:
                return None
            return buf[-1]


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------

simulator = DataSimulator()
