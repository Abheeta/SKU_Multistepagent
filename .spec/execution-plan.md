# Execution Plan

Tasks are ordered by dependency. Each step is self-contained and verifiable.

---

## 1. Scaffold project structure + dependencies [Done]

Create all empty `__init__.py` files and the directory skeleton (`simulator/`, `platform_apis/`, `rules_engine/`, `agents/`, `utils/`). Add `requirements.txt` with pinned versions. Add `.env` with placeholder `GOOGLE_API_KEY`. Verify `uv venv .venv && uv pip install -r requirements.txt` succeeds.

---

## 2. `utils/logger.py` — AgentLogger [Done]

Implement the `AgentLogger` class and the module-level `logger` singleton. Methods: `tick()`, `startup()`, `rule()`, `start()`, `done()`, `error()`, `step()`, `approval_box()`, `brain_start/done/error()`, `manager_prompt()`, `approval_prompt()`. Include the `threading.Lock` for stdout safety and `NO_COLOR` support. Define agent name constants. See `cli-ux.md` for the full format spec.

---

## 3. `config.py` — constants and SKU/platform data [Done]

Define `TICK_INTERVAL_SECONDS`, `HISTORY_BUFFER_SIZE`, `DEFAULT_HISTORY_WINDOW`, `MAX_APPROVAL_CYCLES`, `LLM_MODEL_NAME`, `LLM_TEMPERATURE`, `SKU_IDS`, `PLATFORMS`, and `SKU_PLATFORM_CONFIG` (baseline params for all 4 SKU × 2 platform combinations). No rules yet.

---

## 4. `config.py` — rule definitions [Done]

Add `HARD_RULES` (HR-01, HR-02, HR-03) and `AMBIGUOUS_RULES` (AR-01 through AR-04) with their `condition` lambdas and, for hard rules, `action_type` + `action_params` lambdas. Smoke-test each condition lambda against a sample row dict.

---

## 5. `simulator/data_simulator.py` [Done]

Implement `DataSimulator`: threaded `_run_loop()`, `_generate_row()` with Gaussian noise and all derived field formulas (`contribution_margin`, `roas`, `true_roas`, `velocity_drop_pct`), `get_history()` with `"ALL"` support, `get_latest()`, thread-safe deque buffers, and the module-level `simulator` singleton.

---

## 6. `platform_apis/repricing_api.py` [Done]

Implement `RepricingAPI`: `_prices` dict seeded from `SKU_PLATFORM_CONFIG`, `set_price()` with MAP guardrail, `get_current_price()`, threading lock, and the module-level `repricing_api` singleton.

---

## 7. `platform_apis/ad_spend_api.py` [Done]

Implement `AdSpendAPI`: `_campaigns` dict seeded from `SKU_PLATFORM_CONFIG`, `set_daily_budget()`, `pause_campaign()`, `scale_campaign()` (with clamp), `get_campaign_status()`, threading lock, and the module-level `ad_spend_api` singleton.

---

## 8. `rules_engine/rules_engine.py` [Done]

Implement `RulesEngine`: takes injected API singletons and `ambiguous_queue`, `evaluate()` that checks hard rules first (fires via `_fire_hard_rule()`, skips on match) then checks ambiguous rules (puts first matching trigger dict in queue). Use `logger.rule()` for all output — no bare `print()` calls.

---

## 9. `agents/state_types.py` [Done]

Define all TypedDicts: `SKURow`, `ProposedAction`, `DataAnalysisState`, `RepricingAgentState`, `AdSpendAgentState`, `ApprovalState`, `BrainAgentState`. Use `Annotated[list[BaseMessage], operator.add]` for all `messages` fields.

---

## 10. `agents/data_analysis_agent.py` [Done]

Implement the four internal `@tool` functions (`get_historical_data`, `calculate_stats`, `compare_periods`, `compute_metrics`). Build the `model → should_continue → tools` graph with ephemeral `MemorySaver`. Implement `build_graph()` and `run()` with final message parsing. Call `logger.start/done/step` with `depth=1` and `agent=AGENT_ANALYSIS`.

---

## 11. `agents/repricing_agent.py` [Done]

Implement internal tools (`get_current_price`, `set_price`) wrapping the `repricing_api` singleton via lazy import. Build the identical model → conditional → tool graph. Implement `build_graph()` and `run()` returning `{action_taken, old_price, new_price, success, notes}`. Call `logger.start/done/error` with `depth=1` and `agent=AGENT_REPRICE`.

---

## 12. `agents/ad_spend_agent.py` [Done]

Implement internal tools (`get_campaign_status`, `set_daily_budget`, `pause_campaign`, `scale_campaign`) wrapping `ad_spend_api` via lazy import. Build graph and implement `build_graph()` and `run()` returning `{action_taken, old_budget, new_budget, success, notes}`. Call `logger.start/done/error` with `depth=1` and `agent=AGENT_ADSPEND`.

---

## 13. `agents/approval_agent.py` [Done]

Implement the HITL approval flow: `present_plan_node` with `interrupt()`, `model_node`, `tool_node` with `request_plan_revision` tool, and the routing logic. Implement `get_approval_graph()` (module-level singleton with dedicated `MemorySaver`) and `run_approval()` with the `GraphInterrupt` catch → `input()` → `Command(resume=...)` loop. Use `logger.approval_box()` for the plan display and `logger.approval_prompt()` for manager input — no bare `print()` or `input()` calls.

---

## 14. `agents/sub_agent_tools.py` [Done]

Define the four `@tool` wrappers (`run_data_analysis`, `run_repricing`, `run_ad_spend`, `request_approval`) as thin delegates to each agent's `run()` / `run_approval()`. Generate `uuid`-based `thread_id` in `request_approval`. Export `BRAIN_AGENT_TOOLS` list.

---

## 15. `agents/brain_agent.py` [Done]

Implement nodes: `classify_mode_node`, `force_analysis_node`, `model_node` (LLM with `BRAIN_AGENT_TOOLS`), `tool_node`, `finalize_node`. Wire the full graph with `route_after_classify()` and `should_continue()` routing. Write the system prompt covering all three request types and revision-cycle enforcement. Implement `get_brain_graph()` (singleton with persistent `MemorySaver`) and `invoke_brain_agent()`. Call `logger.brain_start/done/error()` at the entry and exit of `invoke_brain_agent()`.

---

## 16. `main.py` — wiring, threads, and CLI

Implement `main()` (load dotenv, instantiate queue, `RulesEngine`, start simulator, start tick thread, pre-warm Brain Agent). Implement `run_tick_processor()` (sleep loop, `logger.tick()` at each cycle, evaluate rows, drain queue). Implement `run_manager_cli()` using `logger.manager_prompt()` for input. Print the startup banner via `logger.startup()`. Verify end-to-end: simulator ticks, rules fire, approval prompt appears, manager queries return output.
