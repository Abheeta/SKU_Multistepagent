# Multi-Step Agent

A prototype multi-agent system for autonomous e-commerce optimization. It continuously monitors simulated SKU performance data, fires rules automatically, and routes ambiguous decisions through an LLM-powered Brain Agent that requires human-in-the-loop approval before executing any changes.

---

## What it does

Every 5 seconds the system generates fresh performance data (price, ad spend, ROAS, contribution margin, sales velocity) for 4 SKUs across 2 platforms. A rules engine evaluates each row:

- **Hard rules** fire immediately — e.g. price dropped below MAP, negative contribution margin, ROAS below 0.5.
- **Ambiguous rules** (competitor undercut, marginal ROAS, thin margins, velocity drop) are queued for the Brain Agent to investigate and act on with manager approval.

The manager can also type free-form queries at the CLI to ask questions or request actions ("show me ROAS trend for SKU-C", "reduce SKU-A price by 3% on platform_a"), which follow the same analysis → approval → execution flow.

---

## Architecture

```
main.py
  ├── DataSimulator (daemon thread)         generates rows every 5s
  ├── RulesEngine                            evaluates rows; fires hard rules or queues ambiguous
  ├── TickProcessor (daemon thread)          drains ambiguous queue → Brain Agent
  │
  └── Brain Agent (main thread CLI)
        ├── Data Analysis Agent             LangGraph ReAct; answers root-cause and metric queries
        ├── Repricing Agent                 translates instruction → set_price() API call
        ├── Ad Spend Agent                  translates instruction → campaign API call
        └── Approval Agent (HITL)           pauses via interrupt(), reads manager input, resumes
```

The main thread blocks on the manager CLI. The tick processor runs in a background daemon thread. They share a `queue.Queue` — the rules engine puts triggers in, the tick processor drains them one at a time so approval prompts never interleave.

---

## Agents

| Agent | Role |
|---|---|
| **Brain Agent** | Master orchestrator. Classifies the request, enforces mandatory analysis for rules-triggered flows, manages the approval revision cycle (up to 3 attempts), and assembles the final output. |
| **Data Analysis Agent** | Runs statistical analysis over simulator history — trends, period comparisons, derived metrics. Uses tools: `get_historical_data`, `calculate_stats`, `compare_periods`, `compute_metrics`. |
| **Repricing Agent** | Translates a natural-language pricing instruction into a `set_price()` call. Always fetches current price first; respects MAP guardrail. |
| **Ad Spend Agent** | Translates a natural-language ad spend instruction into a campaign API call (`set_daily_budget`, `pause_campaign`, `scale_campaign`). |
| **Approval Agent** | HITL gatekeeper. Presents a formatted plan box to the terminal, pauses via LangGraph `interrupt()`, reads manager input, and resumes. Supports multi-turn revision dialogue. |

---

## Rules

### Hard rules (fire immediately, no LLM)

| ID | Condition | Action |
|---|---|---|
| HR-01 | `net_realized_price < map_price` | Reprice to MAP |
| HR-02 | `contribution_margin < 0` | Pause campaign |
| HR-03 | `roas < 0.5` with active spend | Pause campaign |

### Ambiguous rules (queued → Brain Agent → approval)

| ID | Condition |
|---|---|
| AR-01 | Competitor price > 10% below our listing price |
| AR-02 | True ROAS between 1.0 and 1.5 with active spend |
| AR-03 | Contribution margin positive but below $3.00/unit |
| AR-04 | Sales velocity dropped > 30% vs recent mean |

---

## Project structure

```
multistepagent/
├── main.py                          # Entry point
├── config.py                        # All constants, SKU data, rule definitions
├── requirements.txt
├── .env                             # GOOGLE_API_KEY=...
│
├── simulator/
│   └── data_simulator.py            # Synthetic data generator (threaded)
│
├── platform_apis/
│   ├── repricing_api.py             # Mock repricing API with MAP guardrail
│   └── ad_spend_api.py              # Mock ad spend / campaign API
│
├── rules_engine/
│   └── rules_engine.py             # Hard + ambiguous rule evaluation
│
├── agents/
│   ├── state_types.py               # All TypedDicts (SKURow, BrainAgentState, …)
│   ├── data_analysis_agent.py
│   ├── repricing_agent.py
│   ├── ad_spend_agent.py
│   ├── approval_agent.py
│   ├── sub_agent_tools.py           # @tool wrappers bound to the Brain Agent LLM
│   └── brain_agent.py
│
└── utils/
    └── logger.py                    # AgentLogger singleton — all stdout goes here
```

---

## Setup

**Prerequisites:** Python 3.11+, a Google AI Studio API key.

```bash
# Install uv (fast pip + venv replacement)
pip install uv

# Create virtualenv and install dependencies
uv venv .venv
uv pip install -r requirements.txt

# Activate (Windows)
.venv\Scripts\activate

# Activate (macOS / Linux)
source .venv/bin/activate
```

Add your API key to `.env`:

```
GOOGLE_API_KEY=your_key_here
```

---

## Running

```bash
python main.py
```

You'll see the startup banner, then a `[Manager] >` prompt. The tick processor begins in the background immediately.

**Example queries:**

```
[Manager] > show me ROAS trend for SKU-C on platform_b
[Manager] > what is the contribution margin for SKU-A?
[Manager] > reduce SKU-B price by 5% on platform_a
[Manager] > pause the SKU-D campaign on platform_b
[Manager] > quit
```

---

## Terminal output format

```
──────────────────────────── TICK #3 ────────────────────────────────
[RULES ENGINE] HR-02 fired     SKU-A / platform_a  →  campaign paused
[RULES ENGINE] AR-04 triggered SKU-B / platform_b  →  queued

[BRAIN AGENT] ▶  rules mode | SKU-B / platform_b | AR-04: velocity drop > 30%
  ├─ [DATA ANALYSIS] ▶  analyzing...
  ├─ [DATA ANALYSIS] ✓  velocity −38%  |  true_roas 0.9  |  CM% −3.1
  │
  ├─ [APPROVAL] ▶  waiting for manager...
  │
  │   ╔══════════════════════ APPROVAL REQUIRED ════════════════════════╗
  │   ║  Plan:     Pause campaign + reduce price by 5%                 ║
  │   ║  Reason:   Velocity collapsed, true ROAS below 1              ║
  │   ║  Evidence: 38% velocity drop over last 10 ticks               ║
  │   ║  Actions:  pause_campaign  |  set_price $27.50 → $26.13       ║
  │   ╚══════════════════════════════════════════════════════════════════╝
  │
  │   [Manager approval] approve / reject / ask  (attempt 1/3) > approve
  │
  ├─ [APPROVAL] ✓  approved
  ├─ [REPRICING]  ▶  executing...
  ├─ [REPRICING]  ✓  $27.50 → $26.13
  ├─ [AD SPEND]   ▶  executing...
  ├─ [AD SPEND]   ✓  campaign paused  (was $45.00/day)
  │
[BRAIN AGENT] ✓  done
```

Set `NO_COLOR=1` in your environment to strip all ANSI color codes.

---

## Key design decisions

**Why LangGraph?** Each sub-agent is a `StateGraph` with a ReAct loop (model → tools → model). LangGraph's `interrupt()` / `Command(resume=...)` mechanism is what makes the HITL approval flow possible — the graph serializes its state to a `MemorySaver` checkpointer while blocked on human input and resumes exactly where it left off.

**Why two threads?** The tick processor can block for several seconds on LLM calls. Keeping it on a daemon thread means the main thread stays responsive to manager CLI input throughout.

**Why a shared queue?** The rules engine runs inside the tick processor thread. Ambiguous triggers are put on a `queue.Queue` and drained sequentially by the same thread after rule evaluation, so approval prompts are never interleaved with each other.

**Why lazy imports inside `@tool` functions?** API and simulator singletons are imported at the point of use inside each tool, not at module load. This breaks potential circular import chains and lets Python's import cache guarantee the same singleton object is returned everywhere.

---

## Dependencies

| Package | Version | Purpose |
|---|---|---|
| `langgraph` | 0.2.55 | Agent graph framework (`StateGraph`, `interrupt`, `MemorySaver`) |
| `langchain-core` | 0.3.28 | `@tool`, `BaseMessage`, message types |
| `langchain-google-genai` | 2.0.8 | `ChatGoogleGenerativeAI` (Gemini wrapper) |
| `google-generativeai` | 0.8.3 | Underlying Gemini SDK |
| `python-dotenv` | 1.0.1 | `.env` loading |
