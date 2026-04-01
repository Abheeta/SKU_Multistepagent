# CLI UX Specification

---

## Overview

All output is written to stdout via a single shared `AgentLogger` singleton (`utils/logger.py`). Every agent, the rules engine, and `main.py` import this singleton — never `print()` directly.

---

## Output format

### Tick separator

Printed by the tick processor at the start of each tick cycle (before any rule evaluation).

```
────────────────────────────── TICK #12 ──────────────────────────────
```

Width: 70 chars total. Tick counter is zero-padded to 4 digits once it exceeds 99.

---

### Rules engine lines

One line per event, no indentation.

```
[RULES ENGINE] HR-01 fired     SKU-A / platform_a  →  repriced $27.50 → $24.99
[RULES ENGINE] HR-03 fired     SKU-D / platform_b  →  campaign paused
[RULES ENGINE] AR-02 triggered SKU-B / platform_b  →  queued
[RULES ENGINE] AR-02 skipped   SKU-C / platform_a  →  no rules matched
```

- `fired` = hard rule executed immediately
- `triggered` = ambiguous rule placed on queue
- `skipped` = tick evaluated, nothing matched (only printed in verbose mode; off by default)

---

### Brain Agent block

Wraps the entire lifetime of one `invoke_brain_agent()` call. Sub-agent lines are indented inside it.

```
[BRAIN AGENT] ▶  rules mode | SKU-B / platform_b | AR-02: velocity drop > 30%
  ├─ [DATA ANALYSIS] ▶  analyzing...
  │     · get_historical_data(SKU-B, platform_b, n=50)
  │     · compare_periods(sales_velocity, recent=10, older=20)
  │     · compute_metrics([true_roas, contribution_margin_pct])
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
  │   [Manager approval] approve / reject / ask > _
  │
  ├─ [APPROVAL] ✓  approved
  ├─ [REPRICING]  ▶  executing...
  ├─ [REPRICING]  ✓  $27.50 → $26.13
  ├─ [AD SPEND]   ▶  executing...
  ├─ [AD SPEND]   ✓  campaign paused  (was $45.00/day)
  │
[BRAIN AGENT] ✓  done

```

**Rejection / revision cycle:**

```
[BRAIN AGENT] ▶  rules mode | SKU-B / platform_b | AR-02: velocity drop > 30%
  ├─ [DATA ANALYSIS] ▶  analyzing...
  ├─ [DATA ANALYSIS] ✓  velocity −38%  |  true_roas 0.9
  │
  ├─ [APPROVAL] ▶  waiting for manager...  (attempt 1 / 3)
  │   ...
  │   [Manager approval] approve / reject / ask > reject — don't touch the price
  │
  ├─ [APPROVAL] ✗  rejected — "don't touch the price"
  ├─ [DATA ANALYSIS] ▶  re-analyzing with constraint...
  ├─ [DATA ANALYSIS] ✓  revised plan: pause campaign only
  │
  ├─ [APPROVAL] ▶  waiting for manager...  (attempt 2 / 3)
  │   ...
  │   [Manager approval] approve / reject / ask > approve
  │
  ├─ [APPROVAL] ✓  approved
  ├─ [AD SPEND]   ▶  executing...
  ├─ [AD SPEND]   ✓  campaign paused
  │
[BRAIN AGENT] ✓  done

```

**Max revision cycles exceeded:**

```
  ├─ [APPROVAL] ✗  rejected — attempt 3 / 3 reached
[BRAIN AGENT] ✗  escalated — manual review required for SKU-B / platform_b

```

---

### Manager query flow

```
[Manager] > show me roas trend for SKU-C on platform_b

[BRAIN AGENT] ▶  manager query
  ├─ [DATA ANALYSIS] ▶  analyzing...
  │     · get_historical_data(SKU-C, platform_b, n=50)
  │     · calculate_stats(data, field=roas)
  ├─ [DATA ANALYSIS] ✓  mean 1.8×  |  trend: down  |  std 0.3

[BRAIN AGENT] ✓  ROAS for SKU-C / platform_b (last 50 ticks):
               mean 1.8×, trending down. Std dev 0.3.

[Manager] > _
```

Manager action request (requires approval):

```
[Manager] > reduce SKU-A price by 3% on platform_a

[BRAIN AGENT] ▶  manager action
  ├─ [DATA ANALYSIS] ▶  analyzing...
  ├─ [DATA ANALYSIS] ✓  current price $27.50, CM% 4.2, MAP $22.00
  │
  ├─ [APPROVAL] ▶  waiting for manager...
  │   ...
  │   [Manager approval] approve / reject / ask > approve
  │
  ├─ [APPROVAL] ✓  approved
  ├─ [REPRICING]  ▶  executing...
  ├─ [REPRICING]  ✓  $27.50 → $26.68
  │
[BRAIN AGENT] ✓  done

[Manager] > _
```

---

### Startup sequence

Printed once by `main()` before the CLI loop opens:

```
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  Multi-Step Agent  |  model: gemini-2.0-flash  |  tick: 5s
  SKUs: SKU-A  SKU-B  SKU-C  SKU-D   Platforms: platform_a  platform_b
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  [✓] Simulator started
  [✓] Brain Agent pre-warmed
  [✓] Tick processor started

Type a query or command. Enter "quit" to exit.

[Manager] > _
```

---

### Error lines

```
  ├─ [REPRICING]  ✗  rejected — new price $21.00 below MAP $22.00
  ├─ [AD SPEND]   ✗  error — unexpected API response
[BRAIN AGENT] ✗  error in finalize_node — see above
```

---

## `utils/logger.py` — implementation spec

**Module-level singleton:** `logger = AgentLogger()` — imported everywhere as `from utils.logger import logger`.

**Class `AgentLogger`:**

| Method | Signature | Output |
|---|---|---|
| `tick(n)` | `(n: int)` | Tick separator line |
| `startup(lines)` | `(lines: list[str])` | Banner box + each line prefixed `[✓]` or `[✗]` |
| `rule(event, rule_id, sku_id, platform, detail)` | — | `[RULES ENGINE]` line |
| `start(agent, msg, depth)` | `(agent: str, msg: str, depth: int = 0)` | `├─ [AGENT] ▶  msg` at correct indent |
| `done(agent, msg, depth)` | `(agent: str, msg: str, depth: int = 0)` | `├─ [AGENT] ✓  msg` |
| `error(agent, msg, depth)` | `(agent: str, msg: str, depth: int = 0)` | `├─ [AGENT] ✗  msg` |
| `step(msg, depth)` | `(msg: str, depth: int = 1)` | `│     · msg` — for individual tool calls |
| `approval_box(plan, reasoning, evidence, actions)` | — | The `╔══╗` box |
| `brain_start(mode, detail)` | — | `[BRAIN AGENT] ▶  ...` at depth 0 |
| `brain_done(msg)` | — | `[BRAIN AGENT] ✓  msg` |
| `brain_error(msg)` | — | `[BRAIN AGENT] ✗  msg` |
| `manager_prompt()` | — | Prints `\n[Manager] > ` and returns `input()` result |
| `approval_prompt(attempt, max_attempts)` | — | Prints `│   [Manager approval] ... (attempt N/M) > ` and returns `input()` |

**Depth → indent mapping:**

| depth | prefix |
|---|---|
| 0 | `[BRAIN AGENT]` line (no tree chars) |
| 1 | `  ├─ ` |
| 2 | `  │     ` (for `step()` calls inside a depth-1 agent) |

**Thread safety:** The tick processor and main thread both write to stdout. Use a `threading.Lock` inside `AgentLogger` around every `print()` call to prevent interleaved output.

**Color (optional, `NO_COLOR`-aware):**

| Element | ANSI color |
|---|---|
| `[RULES ENGINE]` | Yellow |
| `[BRAIN AGENT]` | Bold white |
| `[DATA ANALYSIS]` | Cyan |
| `[REPRICING]` | Blue |
| `[AD SPEND]` | Magenta |
| `[APPROVAL]` | Yellow |
| `✓` symbols | Green |
| `✗` symbols | Red |
| `▶` symbols | White |

If `NO_COLOR=1` is set in the environment, all ANSI codes are suppressed. Check once at import time and store as a module-level bool.

---

## Agent names (string constants)

Define in `utils/logger.py` to avoid typos:

```python
AGENT_BRAIN    = "BRAIN AGENT"
AGENT_ANALYSIS = "DATA ANALYSIS"
AGENT_REPRICE  = "REPRICING"
AGENT_ADSPEND  = "AD SPEND"
AGENT_APPROVAL = "APPROVAL"
```
