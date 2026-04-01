# Multi-Step Agent Prototype — Low-Level Design

---

## 1. Dependencies

**`requirements.txt`**
```
langgraph==0.2.55
langchain-core==0.3.28
langchain-google-genai==2.0.8
google-generativeai==0.8.3
python-dotenv==1.0.1
```

**Rationale:**
- `langgraph==0.2.55` — last stable release before the 0.3.x surface shift; ships `interrupt()`, `MemorySaver`, `ToolNode`, and `Command` in their finalized forms.
- `langchain-core==0.3.28` — pairs with the above; provides `@tool`, `BaseMessage`, `HumanMessage`, `AIMessage`, `ToolMessage`, `SystemMessage`.
- `langchain-google-genai==2.0.8` — provides `ChatGoogleGenerativeAI`, wrapping `gemini-2.0-flash` with native function-calling support.
- `google-generativeai==0.8.3` — underlying Gemini SDK; pinned to avoid breaking changes.
- `python-dotenv==1.0.1` — loads `GOOGLE_API_KEY` from `.env` at startup.

**Standard library used (no install needed):** `collections`, `threading`, `time`, `queue`, `typing`, `dataclasses`, `statistics`, `random`, `uuid`, `datetime`, `operator`.

**Environment setup (recommended: `uv`):**
```bash
# Install uv (one-time)
pip install uv

# Create virtualenv and install deps
uv venv .venv
uv pip install -r requirements.txt

# Activate (Windows)
.venv\Scripts\activate
```
`uv` is a drop-in replacement for `pip` + `venv` — same `requirements.txt` format, significantly faster resolution and install. No `pyproject.toml` or config changes needed.

---

## 2. File and Folder Structure

```
multistepagent/
├── .env                             # GOOGLE_API_KEY=...
├── requirements.txt
│
├── config.py                        # All constants, SKU/platform lists, rule definitions
│
├── simulator/
│   ├── __init__.py
│   └── data_simulator.py            # DataSimulator class + module-level singleton
│
├── platform_apis/
│   ├── __init__.py
│   ├── repricing_api.py             # RepricingAPI class + module-level singleton
│   └── ad_spend_api.py              # AdSpendAPI class + module-level singleton
│
├── rules_engine/
│   ├── __init__.py
│   └── rules_engine.py             # RulesEngine class
│
├── agents/
│   ├── __init__.py
│   ├── state_types.py               # All TypedDicts for agent states + SKURow schema
│   ├── data_analysis_agent.py       # Data Analysis Agent graph + run()
│   ├── repricing_agent.py           # Repricing Agent graph + run()
│   ├── ad_spend_agent.py            # Ad Spend Agent graph + run()
│   ├── approval_agent.py            # Approval Agent graph + run_approval() (HITL)
│   ├── brain_agent.py               # Brain Agent graph + invoke_brain_agent()
│   └── sub_agent_tools.py           # @tool wrappers that invoke sub-agent run() functions
│
├── spec/
│   ├── master-plan.md
│   └── lld.md                       # This document
│
└── main.py                          # Entry point: simulator thread + tick processor + CLI
```

---

## 3. File-by-File Specification

---

### `config.py`

**Purpose:** Single source of truth for every constant, identifier, and rule definition. Nothing else imports magic strings — they all import from here.

**Defines:**

| Name | Type | Description |
|---|---|---|
| `TICK_INTERVAL_SECONDS` | `int` | How often the simulator generates a new row per SKU-platform (default: `5`) |
| `HISTORY_BUFFER_SIZE` | `int` | Max rows stored per SKU-platform deque (default: `500`) |
| `DEFAULT_HISTORY_WINDOW` | `int` | Default `n` for `get_history()` calls (default: `50`) |
| `MAX_APPROVAL_CYCLES` | `int` | Max Brain Agent revision loops before escalating (default: `3`) |
| `LLM_MODEL_NAME` | `str` | Gemini model ID: `"gemini-2.0-flash"` |
| `LLM_TEMPERATURE` | `float` | LLM temperature for all agents (default: `0.2`) |
| `SKU_IDS` | `list[str]` | `["SKU-A", "SKU-B", "SKU-C", "SKU-D"]` |
| `PLATFORMS` | `list[str]` | `["platform_a", "platform_b"]` |
| `SKU_PLATFORM_CONFIG` | `dict[tuple[str,str], dict]` | Per-SKU-platform baseline params (landed cost, MAP price, initial listing price, initial ad budget, sales velocity mean, competitor price mean) |
| `HARD_RULES` | `list[dict]` | HR-01, HR-02, HR-03 — each with `id`, `type`, `description`, `condition` (lambda), `action_type`, `action_params` (lambda) |
| `AMBIGUOUS_RULES` | `list[dict]` | AR-01 through AR-04 — each with `id`, `type`, `description`, `condition` (lambda) |

**Rule dict schema:**
```python
# Hard rule
{
    "id": "HR-01",
    "type": "hard",
    "description": str,
    "condition": Callable[[dict], bool],   # takes a row dict
    "action_type": "reprice" | "pause_campaign",
    "action_params": Callable[[dict], dict],
}

# Ambiguous rule
{
    "id": "AR-01",
    "type": "ambiguous",
    "description": str,
    "condition": Callable[[dict], bool],
}
```

**AR-04 note:** Its condition checks `row.get("velocity_drop_pct", 0) > 0.30`. This field is pre-computed by the simulator (see `data_simulator.py`), so the lambda stays simple.

**Depends on:** Nothing (no project imports).

---

### `simulator/data_simulator.py`

**Purpose:** Generates synthetic per-tick SKU margin data. Stores history in bounded deques. Exposes `get_history()` for agent tool use and `get_latest()` for the tick processor.

**Exports:** `DataSimulator` class, `simulator` singleton.

**Class `DataSimulator`:**

| Member | Description |
|---|---|
| `_buffers: dict[tuple[str,str], deque]` | Rolling buffer per `(sku_id, platform)`, `maxlen=HISTORY_BUFFER_SIZE` |
| `_lock: threading.Lock` | Protects `_buffers` for thread-safe reads |
| `_running: bool` | Controls the generation loop |
| `_thread: threading.Thread` | Daemon thread running `_run_loop()` |
| `start()` | Launches `_run_loop()` in a daemon thread |
| `stop()` | Sets `_running = False`; thread exits on next sleep cycle |
| `_run_loop()` | Every `TICK_INTERVAL_SECONDS`: iterates all SKU-platform pairs, calls `_generate_row()`, appends to buffer |
| `_generate_row(sku_id, platform) -> dict` | Generates one `SKURow` dict with Gaussian noise applied to baselines; computes derived fields and `velocity_drop_pct` |
| `get_history(sku_id, platform, n) -> list[dict]` | Returns last `n` rows; accepts `"ALL"` for either argument to merge across all SKUs/platforms; thread-safe |
| `get_latest(sku_id, platform) -> dict \| None` | Returns the single most recent row for a key; thread-safe |

**`_generate_row()` derived field formulas:**
```
pre_ad_contribution_margin = net_realized_price - landed_cost - platform_fees
contribution_margin        = pre_ad_contribution_margin - ad_spend_per_sku
roas                       = net_realized_price * sales_velocity / ad_spend_per_sku
true_roas                  = contribution_margin * sales_velocity / ad_spend_per_sku
velocity_drop_pct          = max(0, (mean_last_10_velocity - current_velocity) / mean_last_10_velocity)
                             — computed from the current buffer contents before appending the new row
                             — set to 0.0 if fewer than 10 rows exist yet
```

**Module-level singleton:** `simulator = DataSimulator()` — initialized at import time, used by tool functions via lazy import.

**Depends on:** `config.py`

---

### `platform_apis/repricing_api.py`

**Purpose:** Mock Repricing API. Maintains in-memory current prices per SKU-platform. Hard guardrail: rejects any price set below MAP.

**Exports:** `RepricingAPI` class, `repricing_api` singleton.

**Class `RepricingAPI`:**

| Member | Description |
|---|---|
| `_prices: dict[tuple[str,str], float]` | Current listing price per key; seeded from `SKU_PLATFORM_CONFIG["listing_price_init"]` |
| `_lock: threading.Lock` | Thread-safety for read/write |
| `set_price(sku_id, platform, new_price) -> dict` | Validates `new_price >= map_price`; updates `_prices`; returns `{success, old_price, new_price, timestamp, rejection_reason}` |
| `get_current_price(sku_id, platform) -> dict` | Returns `{sku_id, platform, current_price, map_price, timestamp}` |

**Depends on:** `config.py`

---

### `platform_apis/ad_spend_api.py`

**Purpose:** Mock Ad Spend API. Maintains in-memory campaign state (budget, status) per SKU-platform.

**Exports:** `AdSpendAPI` class, `ad_spend_api` singleton.

**Class `AdSpendAPI`:**

| Member | Description |
|---|---|
| `_campaigns: dict[tuple[str,str], dict]` | Per-key state: `{budget: float, status: "active"\|"paused", buy_box_status: bool}`; seeded from `SKU_PLATFORM_CONFIG` |
| `_lock: threading.Lock` | Thread-safety |
| `set_daily_budget(sku_id, platform, budget) -> dict` | Sets budget; sets `status="active"` if `budget > 0`; returns `{success, old_budget, new_budget, timestamp}` |
| `pause_campaign(sku_id, platform) -> dict` | Sets `status="paused"`, `budget=0`; returns `{success, sku_id, platform, status, timestamp}` |
| `scale_campaign(sku_id, platform, multiplier) -> dict` | Multiplies current budget by `multiplier` (clamped > 0); returns `{success, old_budget, new_budget, multiplier, timestamp}` |
| `get_campaign_status(sku_id, platform) -> dict` | Returns `{sku_id, platform, budget, status, buy_box_status, timestamp}` |

**Depends on:** `config.py`

---

### `rules_engine/rules_engine.py`

**Purpose:** Evaluates every generated row against all rules on each tick. Fires hard rules directly via API calls. Packages ambiguous rule triggers into a queue for sequential Brain Agent processing.

**Exports:** `RulesEngine` class.

**Class `RulesEngine`:**

| Member | Description |
|---|---|
| `__init__(repricing_api, ad_spend_api, ambiguous_queue)` | Receives the two API singletons and the `queue.Queue` from `main.py` |
| `evaluate(row: dict) -> None` | Called once per row per tick. Checks hard rules first (fires and skips further hard checks on match). Then checks ambiguous rules (puts first matching trigger into `ambiguous_queue`; one trigger per row per tick). |
| `_fire_hard_rule(rule, row) -> None` | Executes the rule's `action_type` directly via the injected API; logs result to console with prefix `[RULES ENGINE]` |

**Hard rule execution logic:**
```
action_type == "reprice"        → repricing_api.set_price(sku_id, platform, action_params(row)["new_price"])
action_type == "pause_campaign" → ad_spend_api.pause_campaign(sku_id, platform)
```

**Ambiguous rule trigger dict placed in queue:**
```python
{
    "mode": "rules",
    "sku_id": str,
    "platform": str,
    "row_data": dict,
    "rule_id": str,
    "rule_description": str,
}
```

**Depends on:** `config.py`, `platform_apis/repricing_api.py`, `platform_apis/ad_spend_api.py`

---

### `agents/state_types.py`

**Purpose:** Centralized home for every TypedDict used across agent state graphs and tool I/O. Single file prevents circular imports (no project file imports here).

**Exports:**

**`SKURow`** (TypedDict) — schema for a simulator-generated data row:
```
sku_id, platform, timestamp, landed_cost, map_price, listing_price,
net_realized_price, platform_fees, ad_spend_per_sku, buy_box_status,
pre_ad_contribution_margin, contribution_margin, sales_velocity,
competitor_price, roas, true_roas, velocity_drop_pct
```

**`ProposedAction`** (TypedDict):
```
type: str        # "reprice" | "adspend"
instruction: str # natural language action description
```

**Agent state TypedDicts** — all use `Annotated[list[BaseMessage], operator.add]` for their `messages` field so LangGraph can merge message lists across nodes:

| TypedDict | Key fields beyond `messages` |
|---|---|
| `DataAnalysisState` | `sku_id`, `platform`, `question`, `context_row`, `root_cause`, `key_evidence`, `confidence`, `recommended_levers`, `query_answer`, `metrics_table`, `time_range` |
| `RepricingAgentState` | `sku_id`, `platform`, `instruction`, `current_data`, `action_taken`, `old_price`, `new_price`, `success`, `notes` |
| `AdSpendAgentState` | `sku_id`, `platform`, `instruction`, `current_data`, `action_taken`, `old_budget`, `new_budget`, `success`, `notes` |
| `ApprovalState` | `plan`, `reasoning`, `evidence`, `proposed_actions`, `approved`, `revision_reason` |
| `BrainAgentState` | `mode`, `sku_id`, `platform`, `row_data`, `rule_id`, `rule_description`, `natural_language_query`, `analysis_result`, `current_plan`, `current_reasoning`, `current_evidence`, `current_actions`, `approval_cycles`, `execution_results`, `final_output`, `request_type` |

**Depends on:** `langchain-core` only.

---

### `agents/data_analysis_agent.py`

**Purpose:** Implements the Data Analysis Agent as a LangGraph `StateGraph`. Answers both root-cause analysis requests (rules-triggered) and metric/narrative queries (manager-triggered).

**Internal `@tool` functions** (defined at module scope, bound to the LLM):

| Tool | Description |
|---|---|
| `get_historical_data(sku_id, platform, n)` | Calls `simulator.get_history()`; supports `"ALL"` for either arg |
| `calculate_stats(data, field)` | Returns `{mean, std, min, max, trend ("up"\|"down"\|"flat"), count}` over a field across rows |
| `compare_periods(data, field, period_a_n, period_b_n)` | Returns `{recent_mean, older_mean, delta, delta_pct, direction}` |
| `compute_metrics(data, metrics)` | Computes one or more of: `roas`, `true_roas`, `gross_revenue`, `gross_margin_pct`, `contribution_margin_pct`, `ad_spend_pct`, `pre_ad_margin_pct` using spec formulas; safe division (returns `None` if denominator = 0) |

**Graph topology:**
```
[model_node] → should_continue() → "tools" → [tool_node] → (loop back)
                                 → "end"  → END
```
Loop continues until the LLM emits a message with no tool calls.

**System prompt enforces:** at least one tool call before forming a conclusion; structured output for root-cause vs. metric query mode.

**Exported functions:**

| Function | Description |
|---|---|
| `build_graph() -> CompiledStateGraph` | Builds and compiles the graph with a fresh ephemeral `MemorySaver` |
| `run(sku_id, platform, question, context_row) -> dict` | Invokes the graph on a new `thread_id`; parses the final AIMessage into a structured output dict |

**Depends on:** `agents/state_types.py`, `simulator/data_simulator.py` (lazy import inside tool), `config.py`

---

### `agents/repricing_agent.py`

**Purpose:** Translates a natural language pricing instruction into a `set_price` API call.

**Internal `@tool` functions:**

| Tool | Description |
|---|---|
| `get_current_price(sku_id, platform)` | Delegates to `repricing_api.get_current_price()` |
| `set_price(sku_id, platform, new_price)` | Delegates to `repricing_api.set_price()`; API rejects prices below MAP |

**Graph topology:** Identical model → conditional → tool → END pattern as Data Analysis Agent.

**System prompt enforces:** call `get_current_price` first; never set price below MAP; report `old_price`, `new_price`, `success`, `notes` in final message.

**Exported functions:**

| Function | Description |
|---|---|
| `build_graph() -> CompiledStateGraph` | Builds graph with fresh ephemeral `MemorySaver` |
| `run(sku_id, platform, instruction, current_data) -> dict` | Returns `{action_taken, old_price, new_price, success, notes}` |

**Depends on:** `agents/state_types.py`, `platform_apis/repricing_api.py` (lazy import inside tool), `config.py`

---

### `agents/ad_spend_agent.py`

**Purpose:** Translates a natural language ad spend instruction into a campaign API call.

**Internal `@tool` functions:**

| Tool | Description |
|---|---|
| `get_campaign_status(sku_id, platform)` | Delegates to `ad_spend_api.get_campaign_status()` |
| `set_daily_budget(sku_id, platform, budget)` | Delegates to `ad_spend_api.set_daily_budget()` |
| `pause_campaign(sku_id, platform)` | Delegates to `ad_spend_api.pause_campaign()` |
| `scale_campaign(sku_id, platform, multiplier)` | Delegates to `ad_spend_api.scale_campaign()` |

**Graph topology:** Identical model → conditional → tool → END pattern.

**System prompt enforces:** call `get_campaign_status` first; report `action_taken`, `old_budget`, `new_budget`, `success`, `notes`.

**Exported functions:**

| Function | Description |
|---|---|
| `build_graph() -> CompiledStateGraph` | Builds graph with fresh ephemeral `MemorySaver` |
| `run(sku_id, platform, instruction, current_data) -> dict` | Returns `{action_taken, old_budget, new_budget, success, notes}` |

**Depends on:** `agents/state_types.py`, `platform_apis/ad_spend_api.py` (lazy import inside tool), `config.py`

---

### `agents/approval_agent.py`

**Purpose:** HITL gatekeeper. Pauses graph execution at the human input node via LangGraph's `interrupt()`, presents the plan to the manager on the terminal, and resumes when the manager responds.

**How `interrupt()` works here:**

1. `present_plan_node` formats and prints the plan to console, then calls `interrupt("Waiting for manager approval")`.
2. LangGraph raises `GraphInterrupt` internally, serializing state to `MemorySaver`.
3. The caller (`run_approval()`) catches `GraphInterrupt`, reads the manager's response via `input()`, and calls `graph.invoke(Command(resume=human_text), config=same_thread_config)` to resume.
4. The graph resumes in `present_plan_node` with the resume value injected as a `HumanMessage`, then routes to `model_node`.
5. The Approval Agent LLM evaluates the accumulated conversation and either approves, calls `request_plan_revision`, or asks a clarifying question (which triggers another `interrupt()` for multi-turn).

**Nodes:**

| Node | Description |
|---|---|
| `present_plan_node` | Prints formatted plan/reasoning/evidence/actions to console; calls `interrupt()`; returns `{messages: [HumanMessage(resume_value)]}` |
| `model_node` | LLM evaluates conversation; emits "APPROVED", calls `request_plan_revision`, or asks a question |
| `tool_node` | Executes `request_plan_revision` if called |

**Graph topology:**
```
[present_plan_node] → [model_node] → should_continue_approval()
                                   → "tools"        → [tool_node] → END (rejected)
                                   → "approved_end" → END
                                   → "ask_human"    → [present_plan_node] (multi-turn loop)
```

**Internal `@tool`:**

| Tool | Description |
|---|---|
| `request_plan_revision(reason)` | Signals plan rejection; returns `"REVISION_REQUESTED: {reason}"`; causes graph to route to `"rejected_end"` |

**Exported functions:**

| Function | Description |
|---|---|
| `get_approval_graph() -> tuple[CompiledStateGraph, MemorySaver]` | Returns the module-level singleton graph and its dedicated `MemorySaver`; lazy-initialized on first call |
| `run_approval(plan, reasoning, evidence, proposed_actions, thread_id) -> dict` | Drives the full `interrupt()` → `input()` → `Command(resume=...)` loop until graph reaches END; returns `{approved: bool, revision_reason: str}` |

**Checkpointer:** A **module-level singleton `MemorySaver`** (not shared with Brain Agent). Each approval session uses a unique `thread_id` passed in from `sub_agent_tools.request_approval`, so sessions never collide in the checkpointer.

**Depends on:** `agents/state_types.py`, `config.py`

---

### `agents/sub_agent_tools.py`

**Purpose:** Defines the four `@tool`-decorated functions that the Brain Agent's LLM calls. Each is a thin wrapper over the corresponding agent's `run()` / `run_approval()` function. This indirection layer prevents circular imports — sub-agent modules never import from `brain_agent.py`.

**Exports:**

| Tool | Wraps | Returns |
|---|---|---|
| `run_data_analysis(sku_id, platform, question, context_row)` | `data_analysis_agent.run()` | Analysis or metric query dict |
| `run_repricing(sku_id, platform, instruction, current_data)` | `repricing_agent.run()` | `{action_taken, old_price, new_price, success, notes}` |
| `run_ad_spend(sku_id, platform, instruction, current_data)` | `ad_spend_agent.run()` | `{action_taken, old_budget, new_budget, success, notes}` |
| `request_approval(plan, reasoning, evidence, proposed_actions)` | `approval_agent.run_approval()` | `{approved: bool, revision_reason: str}` |

`request_approval` generates a fresh `uuid`-based `thread_id` for each call before delegating to `run_approval()`.

**`BRAIN_AGENT_TOOLS`** — exported list `[run_data_analysis, run_repricing, run_ad_spend, request_approval]` — bound to the Brain Agent's LLM.

**Depends on:** `agents/data_analysis_agent.py`, `agents/repricing_agent.py`, `agents/ad_spend_agent.py`, `agents/approval_agent.py`

---

### `agents/brain_agent.py`

**Purpose:** Master orchestrator. Single `StateGraph` whose LLM has all four sub-agent tools. Handles rules-triggered mode, manager informational queries, and manager action requests. Enforces mandatory data analysis for rules-triggered flows and manages the approval revision cycle.

**Nodes:**

| Node | Description |
|---|---|
| `classify_mode_node` | Pure Python (no LLM). Sets `request_type`. For rules mode: builds HumanMessage with rule context and a mandatory data-analysis instruction. For manager mode: passes query through and sets `request_type = "unknown"` (LLM classifies it). |
| `force_analysis_node` | Rules-mode only. Appends a SystemMessage instructing the LLM to call `run_data_analysis` before any other tool. |
| `model_node` | Calls `llm_with_tools.invoke(state["messages"])`; appends AIMessage to state. |
| `tool_node` | `ToolNode(BRAIN_AGENT_TOOLS)` — executes tool calls emitted by `model_node`. |
| `finalize_node` | Scans messages for ToolMessages from `request_approval`, `run_repricing`, `run_ad_spend`; assembles `execution_results`; formats `final_output` string. |

**Graph topology:**
```
[classify_mode_node]
        │
 route_after_classify()
        │
   "rules_mode"  → [force_analysis_node] → [model_node]
   "manager_mode" ──────────────────────→ [model_node]
        │
 should_continue()
        │
   "tools" → [tool_node] → (loop back to model_node)
   "end"   → [finalize_node] → END
```

**Revision cycle enforcement:** The system prompt instructs the LLM that if `request_approval` returns `{approved: false}`, it should re-analyze (optional), reformulate the plan, and re-call `request_approval` — up to `MAX_APPROVAL_CYCLES` times. After that limit, it must emit a final escalation summary. The `approval_cycles` field in state is incremented by the LLM's reasoning (tracked via the conversation), not by a separate node.

**System prompt key rules:**
- Rules mode: always call `run_data_analysis` first; always call `request_approval` before execution.
- Manager informational: call `run_data_analysis` and return result directly — no approval needed.
- Manager action: full analysis → approval → execution flow.
- Revision limit: `MAX_APPROVAL_CYCLES` attempts, then escalate to manual summary.

**Exported functions:**

| Function | Description |
|---|---|
| `get_brain_graph() -> tuple[CompiledStateGraph, MemorySaver]` | Module-level singleton; lazy-initialized on first call. Uses a persistent `MemorySaver` to support the `interrupt()` resume path inside the Approval Agent tool. |
| `invoke_brain_agent(trigger: dict) -> str` | Entry point. Creates a fresh `thread_id` per call (prevents state leakage between invocations). Populates `BrainAgentState`, calls `graph.invoke()`, returns `state["final_output"]`. |

**Trigger dict schemas:**
```python
# Rules-triggered
{"mode": "rules", "sku_id": str, "platform": str,
 "row_data": dict, "rule_id": str, "rule_description": str}

# Manager-triggered
{"mode": "manager", "natural_language_query": str}
```

**Depends on:** `agents/state_types.py`, `agents/sub_agent_tools.py`, `config.py`

---

### `main.py`

**Purpose:** Entry point. Wires all singletons together, starts the simulator and tick processor, and runs the manager CLI.

**Threading model:**

| Thread | What it does |
|---|---|
| `DataSimulator._run_loop()` (daemon) | Generates rows every `TICK_INTERVAL_SECONDS`; started by `simulator.start()` |
| `run_tick_processor()` (daemon) | Every tick: reads latest rows, calls `rules_engine.evaluate()`, drains `ambiguous_queue` sequentially |
| Main thread | Runs `run_manager_cli()` — blocks on `input()` |

The `queue.Queue` (`ambiguous_queue`) is the thread-safe handoff between the rules engine (tick processor thread) and Brain Agent invocations (also tick processor thread, sequentially after evaluation). The main thread never touches `ambiguous_queue`.

**Why two threads:** The main thread must stay responsive to manager CLI input even while the tick processor is blocked on an LLM call (which can take several seconds). Daemon threads die automatically when the main thread exits.

**Key functions:**

| Function | Description |
|---|---|
| `run_tick_processor(simulator, rules_engine, ambiguous_queue)` | Infinite loop: `time.sleep(TICK_INTERVAL_SECONDS)`, then get latest rows and evaluate; drain queue with sequential `invoke_brain_agent()` calls |
| `run_manager_cli()` | Infinite `input()` loop; routes each non-empty query to `invoke_brain_agent({mode: "manager", ...})`; prints `final_output`; exits on `"quit"` |
| `main()` | Calls `load_dotenv()`; instantiates `ambiguous_queue`; creates `RulesEngine`; calls `simulator.start()`; starts tick thread; pre-warms Brain Agent graph; calls `run_manager_cli()` |

**Console output prefixes:**

| Prefix | Event |
|---|---|
| `[RULES ENGINE]` | Hard rule fires or ambiguous rule queued |
| `[BRAIN AGENT]` | Brain Agent start, result, or escalation |
| `=== APPROVAL REQUIRED ===` | Approval Agent plan presentation |
| `[Manager] > ` | Manager CLI input prompt |

**Depends on:** All project modules, `python-dotenv`, stdlib (`threading`, `queue`, `time`).

---

## 4. Import Graph

```
config.py
    ↑
    ├── simulator/data_simulator.py     → singleton: simulator
    ├── platform_apis/repricing_api.py  → singleton: repricing_api
    ├── platform_apis/ad_spend_api.py   → singleton: ad_spend_api
    │
    ├── agents/state_types.py           (langchain-core only; no project imports)
    │       ↑
    │       ├── agents/data_analysis_agent.py   (lazy import: simulator singleton)
    │       ├── agents/repricing_agent.py        (lazy import: repricing_api singleton)
    │       ├── agents/ad_spend_agent.py         (lazy import: ad_spend_api singleton)
    │       └── agents/approval_agent.py         (no API imports)
    │               ↑
    │               └── agents/sub_agent_tools.py  (imports all agent run() functions)
    │                       ↑
    │                       └── agents/brain_agent.py  (imports BRAIN_AGENT_TOOLS)
    │
    └── rules_engine/rules_engine.py   (imports repricing_api, ad_spend_api directly)

main.py  → imports all of the above
```

**Lazy imports inside `@tool` functions** (e.g., `from simulator.data_simulator import simulator`) prevent circular imports at module load time. Python's import cache guarantees the same singleton object is returned on every import.

---

## 5. MemorySaver Strategy

| Agent | Checkpointer | Rationale |
|---|---|---|
| Brain Agent | Module-level singleton in `brain_agent.py` | Must persist across the `interrupt()` / `Command(resume=...)` cycle inside the Approval Agent tool |
| Approval Agent | Module-level singleton in `approval_agent.py` | Must persist between the `graph.invoke()` that hits `interrupt()` and the `graph.invoke(Command(resume=...))` that resumes it; dedicated instance prevents Brain state from leaking in |
| Data Analysis Agent | Fresh per `run()` call | Stateless across invocations; no HITL; ephemeral `MemorySaver` is fine |
| Repricing Agent | Fresh per `run()` call | Same rationale |
| Ad Spend Agent | Fresh per `run()` call | Same rationale |

Each Brain Agent invocation and each Approval Agent session gets a unique `uuid`-based `thread_id`, so concurrent or sequential calls never share checkpoint state.

---

## 6. Environment Setup

**`.env` file:**
```
GOOGLE_API_KEY=your_google_api_key_here
```

`ChatGoogleGenerativeAI` reads `GOOGLE_API_KEY` from the environment automatically. `main.py` calls `load_dotenv()` as its first action before any agent imports touch the LLM.
