# Multi-Step Agent Prototype — Master Spec

## Context

A beauty distributor is losing money across three fronts: 700 SKUs sold below landed cost, 25% MAP violation rate, and $280K in ad spend going to SKUs that don't win the buy box. The root cause is siloed data — pricing and ads operate independently with no shared SKU-level margin reality.

The long-term solution is a unified decision system: a **Unified View** (SKU-level margin data) feeds a **Rules Engine**, which either fires deterministic actions directly or triggers an **agentic Decision Copilot** for ambiguous situations requiring trade-off reasoning. The Copilot must get human approval before executing any action.

This prototype simulates the full pipeline with mocked data and platform APIs to demonstrate the agentic architecture end-to-end.

---

## Scope Boundaries (Prototype)

- **4 SKUs** across **2 platforms** (Platform A = Amazon-like, Platform B = Shopify-like)
- Data is **simulated** — no real platform APIs
- Human-in-the-loop approval happens via **terminal/CLI interaction**
- No persistence layer (in-memory state only)
- No web UI, no dashboards

---

## Tech Stack

| Layer | Choice | Reason |
|---|---|---|
| Language | Python 3.11+ | Simplicity, ecosystem |
| Agent Framework | LangGraph | Native support for stateful multi-agent graphs, tool nodes, HITL interrupts |
| LLM | Google Gemini free tier — `gemini-2.0-flash` via `langchain-google-genai` | Free tier, strong reasoning, generous limits |
| LangChain | `langchain-core`, `langchain-google-genai` | LangGraph builds on LangChain tool/message interfaces |
| Data | In-memory `collections.deque` | Simple rolling window, no DB needed |
| Scheduling | Python `time.sleep` loop | Simulate periodic data generation |
| Config | Plain Python dicts / constants | Rules engine config |

**LangGraph pattern used:** Each agent is a LangGraph `StateGraph` with tool-calling nodes. Sub-agents (Data Analysis, Repricing, Ad Spend) are invoked as tools by their parent graphs. The Approval Agent uses LangGraph's `interrupt()` mechanism for human-in-the-loop pausing.

---

## System Components

### 1. Data Simulator

**Purpose:** Replaces the ETL pipeline. Generates synthetic SKU-level margin data on a configurable interval.

**What it generates per tick (per SKU × platform):**
- `sku_id`, `platform`, `timestamp`
- `landed_cost`, `map_price`, `listing_price`, `net_realized_price`
- `platform_fees`, `ad_spend_per_sku`
- `buy_box_status` (boolean)
- `pre_ad_contribution_margin` = net_realized_price - landed_cost - platform_fees
- `contribution_margin` = pre_ad_contribution_margin - ad_spend_per_sku
- `sales_velocity` (units sold in window), `competitor_price`
- `roas` = net_realized_price × sales_velocity / ad_spend_per_sku (per-tick)
- `true_roas` = contribution_margin × sales_velocity / ad_spend_per_sku (per-tick)

**Storage:** Rolling buffer of last 500 generations per SKU-platform pair using `collections.deque(maxlen=500)`.

**Exposed function:** `get_history(sku_id, platform, n=50)` → returns last `n` records as list of dicts. This is the tool the Data Analysis Agent calls.

**Generation interval:** Configurable constant (e.g., 5 seconds for demo).

---

### 2. Platform API Mocks

Two independent Python modules simulating platform action APIs.

**Repricing API**
- `set_price(sku_id, platform, new_price)` → returns `{success, old_price, new_price, timestamp}`
- `get_current_price(sku_id, platform)` → returns current listing price
- Validates: new price must be >= MAP price (hard guardrail baked into the mock)

**Ad Spend API**
- `set_daily_budget(sku_id, platform, budget)` → adjust spend
- `pause_campaign(sku_id, platform)` → zero out spend
- `scale_campaign(sku_id, platform, multiplier)` → scale by factor
- `get_campaign_status(sku_id, platform)` → returns current budget, status, buy_box_status

Both return structured responses that agents can inspect to confirm actions took effect.

---

### 3. Rules Engine

**Purpose:** Evaluates each new data row on every generation tick. Routes to either direct action (hard rules) or the agentic system (ambiguous rules).

**Hard Rules (deterministic — fires immediately, no agent needed):**
| Rule ID | Condition | Action |
|---|---|---|
| HR-01 | `listing_price < map_price` | Call Repricing API: set price to MAP |
| HR-02 | `contribution_margin < 0` AND `buy_box_status == False` | Call Ad Spend API: pause campaign |
| HR-03 | `listing_price < landed_cost` | Call Repricing API: set price to landed_cost × 1.1 |

**Ambiguous Rules (triggers agentic flow):**
| Rule ID | Condition | Why Ambiguous |
|---|---|---|
| AR-01 | `contribution_margin < 0` AND `buy_box_status == True` | Winning buy box but losing money — reprice up (risk losing box) or cut ads? |
| AR-02 | `ad_spend_per_sku > pre_ad_contribution_margin × 0.5` AND `buy_box_status == True` | Ad spend eating >50% of margin while winning — reduce or hold? |
| AR-03 | `competitor_price < listing_price × 0.95` AND `contribution_margin > 0` | Competitor undercutting by >5% — match price or accept lost volume? |
| AR-04 | `sales_velocity` drops >30% vs 10-period average AND `contribution_margin > 0` | Healthy margin but falling sales — pricing or ads problem? |

When an ambiguous rule fires, the engine packages `{sku_id, platform, row_data, rule_id, rule_description}` and invokes the Brain Agent.

---

## Agentic Framework

All agents are implemented as LangGraph `StateGraph` instances with tool-calling nodes. The framework's built-in tool node handles the tool call → result → model loop. Sub-agents are wrapped as callable tools for their parent agents.

---

### Brain Agent Entry Points

The Brain Agent has **two distinct entry modes**:

**Mode 1: Rules-triggered**
- Input: `{sku_id, platform, row_data, rule_id, rule_description, mode: "rules"}`
- The Brain Agent **must** call the Data Analysis Agent at least once before forming a plan (enforced via system prompt and graph conditional edges)

**Mode 2: Manager-triggered**
- Input: `{natural_language_query: str, mode: "manager"}` — e.g. "SKU-B on Platform A seems to have declining sales, investigate and suggest what to do"
- The Brain Agent interprets the manager's intent and routes accordingly:
  - **Informational query** → routes to Data Analysis Agent, returns a metric report or narrative back to the manager. No approval flow needed. Examples: "What's the ROAS for SKU-A on Platform B?", "Show me gross margin across all SKUs", "Which SKUs have the worst True ROAS?"
  - **Action request** → optional data analysis, then plan formulation → approval flow → execution. Examples: "Pause ads on SKU-C, it's wasting spend", "Fix pricing on SKU-D Platform A"
  - **Ambiguous request** → Brain Agent may ask a clarifying question or default to analysis-first
- The manager can reference a specific SKU/platform or ask cross-SKU aggregate questions

Only action requests go through the Approval Agent — informational queries are answered directly.

---

### Agent 1: Data Analysis Agent

**Role:** Root cause investigator. Given a SKU, platform, and a described problem, it queries historical data and performs analysis to identify what is driving the situation.

**LangGraph structure:** `StateGraph` with a tool-calling model node and a tool execution node (looped until the model emits a final analysis message).

**Entry input:**
```
{
  "sku_id": str,
  "platform": str,
  "question": str,
  "context_row": dict | None
}
```

**Tools available (as LangChain tools):**
- `get_historical_data(sku_id, platform, n)` → wraps `data_simulator.get_history()`; pass `sku_id="ALL"` and/or `platform="ALL"` to fetch across all SKUs/platforms
- `calculate_stats(data, field)` → mean, std, trend, min/max over a field
- `compare_periods(data, field, period_a_n, period_b_n)` → recent vs older average
- `compute_metrics(data, metrics)` → computes one or more of the following derived metrics over the provided rows:

| Metric | Formula |
|---|---|
| ROAS | `sum(net_realized_price × sales_velocity) / sum(ad_spend_per_sku)` |
| True ROAS | `sum(contribution_margin × sales_velocity) / sum(ad_spend_per_sku)` — ROAS after all costs |
| Gross Revenue | `sum(net_realized_price × sales_velocity)` |
| Gross Margin % | `sum(net_realized_price - landed_cost) × sales_velocity / gross_revenue` |
| Contribution Margin % | `sum(contribution_margin × sales_velocity) / gross_revenue` |
| Ad Spend % of Revenue | `sum(ad_spend_per_sku) / gross_revenue` |
| Pre-ad Margin % | `sum(pre_ad_contribution_margin × sales_velocity) / gross_revenue` |

These metrics can be computed per-SKU, per-platform, or aggregated across all SKUs/platforms depending on what data is passed in.

**Behaviour:** Iteratively queries data, computes stats/metrics, and builds a narrative. Used both for root-cause diagnosis (rules-triggered) and direct metric reporting (manager query). May call tools multiple times to drill into different dimensions.

**Output (root cause mode):**
```
{
  "root_cause": str,
  "key_evidence": [str],
  "confidence": "high|medium|low",
  "recommended_levers": [str]
}
```

**Output (metric query mode):**
```
{
  "query_answer": str,         # narrative answer to the manager's question
  "metrics_table": dict,       # computed values, keyed by SKU/platform
  "time_range": str            # e.g. "last 50 generations"
}
```

---

### Agent 2: Repricing Agent

**Role:** Translates a natural language repricing instruction into a precise API call and executes it.

**Entry input:**
```
{
  "sku_id": str,
  "platform": str,
  "instruction": str,
  "current_data": dict
}
```

**Tools available:**
- `get_current_price(sku_id, platform)`
- `set_price(sku_id, platform, new_price)`

**Output:** `{action_taken: str, old_price, new_price, success: bool, notes: str}`

---

### Agent 3: Ad Spend Agent

**Role:** Translates a natural language ad spend instruction into a precise API call and executes it.

**Entry input:**
```
{
  "sku_id": str,
  "platform": str,
  "instruction": str,
  "current_data": dict
}
```

**Tools available:**
- `get_campaign_status(sku_id, platform)`
- `set_daily_budget(sku_id, platform, budget)`
- `pause_campaign(sku_id, platform)`
- `scale_campaign(sku_id, platform, multiplier)`

**Output:** `{action_taken: str, old_budget, new_budget, success: bool, notes: str}`

---

### Agent 4: Approval Agent

**Role:** Human-in-the-loop gatekeeper. Receives a plan from the Brain Agent, presents it to the human manager via terminal chat, and either secures approval or signals back that the plan needs revision.

**LangGraph structure:** Uses LangGraph's `interrupt()` to pause graph execution at the human input node, resuming with the manager's response. This is the idiomatic HITL pattern in LangGraph.

**Entry input:**
```
{
  "plan": str,
  "reasoning": str,
  "evidence": [str],
  "proposed_actions": [
    {"type": "reprice|adspend", "instruction": str}
  ]
}
```

**Interface:** CLI — prints formatted plan + evidence to terminal, reads manager response via `input()` (wrapped in LangGraph's interrupt mechanism).

**Tools available:**
- `request_plan_revision(reason)` → terminates approval session, returns revision signal to Brain Agent

**Behaviour:**
1. Presents plan, reasoning, and evidence in structured terminal output
2. Multi-turn conversation — manager can ask questions, request changes, approve, or reject
3. On approval → returns `{approved: true}` to Brain Agent
4. On rejection after 2 rounds → calls `request_plan_revision(reason)`, terminates session

---

### Agent 5: Brain Agent

**Role:** Master orchestrator. Entry point for both the rules engine trigger and manager natural language queries. Drives the analysis → plan → approval → execution loop.

**LangGraph structure:** Central `StateGraph` with conditional routing:
- After entry: if mode is `"rules"`, route to mandatory data analysis node; if mode is `"manager"`, route directly to plan formulation (data analysis is optional)
- After plan: always route to approval node
- After approval: if approved → execution nodes; if revision requested → back to analysis/formulation (max 3 cycles)

**Tools available:**
- `run_data_analysis(sku_id, platform, question, context_row)` → invokes Data Analysis Agent graph
- `run_repricing(sku_id, platform, instruction, current_data)` → invokes Repricing Agent graph
- `run_ad_spend(sku_id, platform, instruction, current_data)` → invokes Ad Spend Agent graph
- `request_approval(plan, reasoning, evidence, proposed_actions)` → invokes Approval Agent graph

**Invocation:** Sequential / blocking. If multiple ambiguous rules fire in a single tick, they queue and run one at a time.

**Behaviour:**
1. **Rules-triggered:** Mandatory ≥1 call to `run_data_analysis` → plan formulation → `request_approval` → execute if approved
2. **Manager-triggered (informational):** Calls `run_data_analysis` with the manager's question → returns metric report or narrative directly to the manager. No approval flow.
3. **Manager-triggered (action):** Optional `run_data_analysis` → plan formulation → `request_approval` → execute if approved
4. **On revision request:** Re-analyse (optional), reformulate plan, re-submit. Max 3 attempts, then output a summary for the manager to act on manually.

**Output:** Execution report — what was decided, what was approved, API call outcomes.

---

## Data Flow Diagram

```
[Data Simulator] ──tick──> [Rules Engine]     Manager NL Query
                                │              (metric or action)
                    ┌───────────┴───────────┐        │
                 Hard Rule              Ambiguous     │
                    │                   Rule          │
           Direct API Call       ┌──────▼─────────────▼──────┐
         (Repricing/AdSpend)     │        Brain Agent          │
                                 │  rules | info | action mode │
                                 └─────────────┬──────────────┘
                                               │
                              ┌────────────────┴───────────────────┐
                         Informational                          Rules / Action
                         (manager query)                             │
                              │                      ┌──────────────▼──────────────┐
                 ┌────────────▼──────────┐           │  Data Analysis Agent         │
                 │  Data Analysis Agent   │           │  (mandatory if rules-mode,   │
                 │  compute_metrics /     │           │   optional if action-mode)   │
                 │  answer question       │           └──────────────┬──────────────┘
                 └────────────┬──────────┘                          │ root cause + evidence
                              │ metric report                ┌───────▼──────────────┐
                     Return to Manager                       │  Plan Formulation     │
                                                             └───────┬──────────────┘
                                                                     │
                                                        ┌────────────▼─────────────┐
                                                        │     Approval Agent        │
                                                        │  (HITL via interrupt())   │
                                                        └────────────┬─────────────┘
                                                                     │
                                                         Approved? ──┴── Rejected?
                                                             │                │
                                                      Execute Plan     Revision Request
                                                             │         (max 3 cycles)
                                                    ┌────────┴────────┐
                                              [Repricing Agent] [Ad Spend Agent]
```

---

## Agent Interaction Protocol

- Sub-agents (Data Analysis, Repricing, Ad Spend) are invoked as LangChain `@tool`-decorated functions that internally run their own LangGraph. The parent Brain Agent calls them via its tool node, blocking until the sub-graph completes.
- The Approval Agent is invoked similarly but uses `interrupt()` internally — execution pauses at the human input step and resumes when the Brain Agent supplies the human's response (via `graph.invoke` with the resume value).
- No message bus, no async queues — all synchronous for prototype simplicity.

---

## Rules Engine Configuration

Rules are defined as Python dicts:
```python
{
  "id": "AR-01",
  "type": "ambiguous",          # or "hard"
  "condition": lambda row: ..., # callable -> bool
  "description": "...",         # passed to Brain Agent
  "action": callable            # hard rules only: direct API call
}
```

Configurable without touching agent code.

---

## Demo / Verification Flow

1. Start the main loop — data simulator begins ticking
2. Hard rule fires → API call logged automatically to console
3. Ambiguous rule fires → Brain Agent activates, console shows analysis progress
4. Approval Agent prints plan to terminal, manager types responses
5. On approval → execution agents fire, results logged
6. On rejection → Brain Agent revises, re-submits (console shows cycle count)
7. Separately: manager types a natural language query directly to trigger Brain Agent in manager-mode

**Scenario seeds to test:**
- Seed a SKU with `contribution_margin < 0` and `buy_box_status = True` → triggers AR-01, Brain Agent must analyse before planning
- Manager types: "What is the ROAS and True ROAS for all SKUs on Platform A?" → Brain routes to Data Analysis, returns metric table, no approval needed
- Manager types: "Give me gross revenue and gross margin % across all SKUs for the last 20 generations" → cross-SKU aggregate report returned directly
- Manager types: "SKU-C Platform B is losing buy box share, what should we do?" → Brain routes to action flow, approval required
- Attempt to reprice below MAP → confirm API mock rejects it
- Reject the plan 3 times → confirm Brain Agent escalates gracefully

---

## Out of Scope for Prototype

- Real platform API integration
- Web UI or dashboard
- Persistent storage / database
- Authentication / secrets management
- Concurrent multi-SKU agent runs
- Rule threshold auto-tuning
