# config.py — single source of truth for all constants, identifiers, and rule definitions

# ---------------------------------------------------------------------------
# Timing / buffer constants
# ---------------------------------------------------------------------------

TICK_INTERVAL_SECONDS: int = 120
HISTORY_BUFFER_SIZE: int = 500
DEFAULT_HISTORY_WINDOW: int = 50
MAX_APPROVAL_CYCLES: int = 3

# ---------------------------------------------------------------------------
# LLM constants
# ---------------------------------------------------------------------------

LLM_MODEL_NAME: str = "gemini-2.0-flash"
LLM_TEMPERATURE: float = 0.2

# ---------------------------------------------------------------------------
# SKU / platform identifiers
# ---------------------------------------------------------------------------

SKU_IDS: list[str] = ["SKU-A", "SKU-B", "SKU-C", "SKU-D"]
PLATFORMS: list[str] = ["platform_a", "platform_b"]

# ---------------------------------------------------------------------------
# Per-SKU-platform baseline parameters
#
# Keys: (sku_id, platform)  →  dict with fields:
#   landed_cost           — merchant's fully-loaded unit cost (USD)
#   map_price             — minimum advertised price; hard floor for repricing
#   listing_price_init    — initial listing / buy-box price
#   ad_budget_init        — initial daily ad spend (USD)
#   sales_velocity_mean   — mean units sold per tick (used by simulator Gaussian)
#   competitor_price_mean — mean competitor listing price (used by simulator Gaussian)
# ---------------------------------------------------------------------------

SKU_PLATFORM_CONFIG: dict[tuple[str, str], dict] = {
    # ---- SKU-A (mid-range product) ----------------------------------------
    ("SKU-A", "platform_a"): {
        "landed_cost": 25.00,
        "map_price": 39.99,
        "listing_price_init": 49.99,
        "ad_budget_init": 50.00,
        "sales_velocity_mean": 10.0,
        "competitor_price_mean": 48.50,
    },
    ("SKU-A", "platform_b"): {
        "landed_cost": 25.00,
        "map_price": 39.99,
        "listing_price_init": 47.99,
        "ad_budget_init": 35.00,
        "sales_velocity_mean": 7.0,
        "competitor_price_mean": 46.00,
    },
    # ---- SKU-B (premium product) ------------------------------------------
    ("SKU-B", "platform_a"): {
        "landed_cost": 60.00,
        "map_price": 89.99,
        "listing_price_init": 119.99,
        "ad_budget_init": 100.00,
        "sales_velocity_mean": 5.0,
        "competitor_price_mean": 115.00,
    },
    ("SKU-B", "platform_b"): {
        "landed_cost": 60.00,
        "map_price": 89.99,
        "listing_price_init": 114.99,
        "ad_budget_init": 70.00,
        "sales_velocity_mean": 3.5,
        "competitor_price_mean": 112.00,
    },
    # ---- SKU-C (budget product) -------------------------------------------
    ("SKU-C", "platform_a"): {
        "landed_cost": 8.00,
        "map_price": 14.99,
        "listing_price_init": 19.99,
        "ad_budget_init": 20.00,
        "sales_velocity_mean": 25.0,
        "competitor_price_mean": 18.50,
    },
    ("SKU-C", "platform_b"): {
        "landed_cost": 8.00,
        "map_price": 14.99,
        "listing_price_init": 18.99,
        "ad_budget_init": 15.00,
        "sales_velocity_mean": 18.0,
        "competitor_price_mean": 17.50,
    },
    # ---- SKU-D (niche product) --------------------------------------------
    ("SKU-D", "platform_a"): {
        "landed_cost": 40.00,
        "map_price": 69.99,
        "listing_price_init": 89.99,
        "ad_budget_init": 75.00,
        "sales_velocity_mean": 3.0,
        "competitor_price_mean": 85.00,
    },
    ("SKU-D", "platform_b"): {
        "landed_cost": 40.00,
        "map_price": 69.99,
        "listing_price_init": 84.99,
        "ad_budget_init": 50.00,
        "sales_velocity_mean": 2.0,
        "competitor_price_mean": 82.00,
    },
}

# ---------------------------------------------------------------------------
# Rule definitions
#
# Hard rule schema:
#   id, type, description,
#   condition: Callable[[dict], bool]   — takes a row dict
#   action_type: "reprice" | "pause_campaign"
#   action_params: Callable[[dict], dict]
#
# Ambiguous rule schema:
#   id, type, description,
#   condition: Callable[[dict], bool]
#
# Hard rules are evaluated in order; the first match fires and no further
# hard rules are checked for that row (see RulesEngine.evaluate).
# ---------------------------------------------------------------------------

HARD_RULES: list[dict] = [
    {
        # MAP violation — net realized price dropped below minimum advertised price.
        # Reprices immediately to MAP to stay legally compliant.
        "id": "HR-01",
        "type": "hard",
        "description": (
            "Net realized price is below MAP. Reprice to MAP immediately."
        ),
        "condition": lambda row: row.get("net_realized_price", 0) < row.get("map_price", 0),
        "action_type": "reprice",
        "action_params": lambda row: {"new_price": row["map_price"]},
    },
    {
        # Negative contribution margin — ad spend is eroding unit economics entirely.
        # Pause campaign to stop compounding losses until a plan is in place.
        "id": "HR-02",
        "type": "hard",
        "description": (
            "Contribution margin is negative. Pause ad campaign to stop compounding losses."
        ),
        "condition": lambda row: row.get("contribution_margin", 0) < 0,
        "action_type": "pause_campaign",
        "action_params": lambda row: {},
    },
    {
        # Critically low ROAS (< 0.5) — spending $2+ to generate $1 of revenue.
        # Only fires when there is active ad spend so the ratio is meaningful.
        "id": "HR-03",
        "type": "hard",
        "description": (
            "ROAS below 0.5 with active ad spend. Pause campaign to prevent runaway losses."
        ),
        "condition": lambda row: (
            row.get("ad_spend_per_sku", 0) > 0
            and row.get("roas", float("inf")) < 0.5
        ),
        "action_type": "pause_campaign",
        "action_params": lambda row: {},
    },
]

AMBIGUOUS_RULES: list[dict] = [
    {
        # Competitor undercut — competitor is listing more than 10 % below our price.
        # May warrant a strategic reprice; needs analysis before acting.
        "id": "AR-01",
        "type": "ambiguous",
        "description": (
            "Competitor price is more than 10 % below our listing price. "
            "Consider a strategic reprice to defend buy-box position."
        ),
        "condition": lambda row: (
            row.get("competitor_price", float("inf"))
            < row.get("listing_price", 0) * 0.90
        ),
    },
    {
        # Weak true ROAS — ad spend is marginally profitable (true ROAS between 1.0 and 1.5).
        # May justify budget reduction or creative refresh; needs analysis.
        "id": "AR-02",
        "type": "ambiguous",
        "description": (
            "True ROAS is between 1.0 and 1.5 with active ad spend. "
            "Ad efficiency is marginal; consider adjusting budget or targeting."
        ),
        "condition": lambda row: (
            row.get("ad_spend_per_sku", 0) > 0
            and 1.0 <= row.get("true_roas", float("inf")) < 1.5
        ),
    },
    {
        # Margin squeeze — contribution margin is positive but dangerously thin (< $3 / unit).
        # Warrants investigation into cost structure or pricing before hard rules trigger.
        "id": "AR-03",
        "type": "ambiguous",
        "description": (
            "Contribution margin is positive but below $3.00 per unit. "
            "Margin is at risk; analyse cost structure or consider a price increase."
        ),
        "condition": lambda row: 0 < row.get("contribution_margin", 0) < 3.00,
    },
    {
        # Velocity drop — sales velocity has fallen more than 30 % vs recent mean.
        # velocity_drop_pct is pre-computed by DataSimulator before each row is appended.
        "id": "AR-04",
        "type": "ambiguous",
        "description": (
            "Sales velocity has dropped more than 30 % vs the recent mean. "
            "Investigate demand shift, pricing, or competitor activity."
        ),
        "condition": lambda row: row.get("velocity_drop_pct", 0) > 0.30,
    },
]
