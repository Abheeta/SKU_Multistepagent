"""main.py — Entry point.

Wires all singletons together, starts the simulator and tick processor threads,
and runs the manager CLI on the main thread.

Threading model
---------------
  * DataSimulator._run_loop()  (daemon) — generates rows every TICK_INTERVAL_SECONDS
  * run_tick_processor()       (daemon) — reads latest rows, evaluates rules, drains queue
  * Main thread                         — runs run_manager_cli(), blocks on input()
"""

import queue
import threading
import time

from dotenv import load_dotenv

from config import (
    LLM_MODEL_NAME,
    PLATFORMS,
    SKU_IDS,
    TICK_INTERVAL_SECONDS,
)
from platform_apis.ad_spend_api import ad_spend_api
from platform_apis.repricing_api import repricing_api
from rules_engine.rules_engine import RulesEngine
from simulator.data_simulator import simulator
from agents.brain_agent import get_brain_graph, invoke_brain_agent
from utils.logger import logger


# ---------------------------------------------------------------------------
# Tick logic (shared between first tick and the recurring loop)
# ---------------------------------------------------------------------------

def _do_tick(
    tick_counter: int,
    sim,
    rules_engine: RulesEngine,
    ambiguous_queue: queue.Queue,
) -> None:
    """Evaluate all SKU-platform rows, print aggregated summary, process one AR trigger."""
    logger.tick(tick_counter)

    results = []
    for sku_id in SKU_IDS:
        for platform in PLATFORMS:
            row = sim.get_latest(sku_id, platform)
            if row is not None:
                result = rules_engine.evaluate(row)
                results.append(result)

    logger.tick_summary(results, queue_size=ambiguous_queue.qsize())


# ---------------------------------------------------------------------------
# Tick processor thread
# ---------------------------------------------------------------------------

def run_tick_processor(
    sim,
    rules_engine: RulesEngine,
    ambiguous_queue: queue.Queue,
) -> None:
    """Daemon thread: fire first tick immediately, then repeat every TICK_INTERVAL_SECONDS."""
    tick_counter = 0

    # First tick runs right away (simulator may not have data yet; rows will be None and skipped)
    tick_counter += 1
    _do_tick(tick_counter, sim, rules_engine, ambiguous_queue)

    while True:
        time.sleep(TICK_INTERVAL_SECONDS)
        tick_counter += 1
        _do_tick(tick_counter, sim, rules_engine, ambiguous_queue)


# ---------------------------------------------------------------------------
# Manager CLI
# ---------------------------------------------------------------------------

def run_manager_cli(ambiguous_queue: queue.Queue) -> None:
    """Main-thread loop: drain AR queue, then read manager input."""
    while True:
        # Process all pending ambiguous-rule triggers on the main thread so that
        # the approval agent's input() calls don't race with the manager prompt.
        while True:
            try:
                trigger = ambiguous_queue.get_nowait()
            except queue.Empty:
                break
            rule_id = trigger.get("rule_id", "")
            sku_id = trigger.get("sku_id", "")
            platform = trigger.get("platform", "")
            logger.rule(
                event="PROCESSING",
                rule_id=rule_id,
                sku_id=sku_id,
                platform=platform,
                detail="→ Brain Agent",
            )
            invoke_brain_agent(trigger)
            ambiguous_queue.task_done()

        query = logger.manager_prompt()
        if not query:
            continue
        if query.strip().lower() == "quit":
            break
        trigger = {
            "mode": "manager",
            "natural_language_query": query.strip(),
        }
        invoke_brain_agent(trigger)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    # 1. Load environment variables (.env → GOOGLE_API_KEY)
    load_dotenv()

    # 2. Shared queue for ambiguous rule triggers
    ambiguous_queue: queue.Queue = queue.Queue()

    # 3. Rules engine (injected with API singletons and the queue)
    rules_engine = RulesEngine(repricing_api, ad_spend_api, ambiguous_queue)

    # 4. Start the data simulator
    simulator.start()

    # 5. Pre-warm the Brain Agent graph (forces LLM init before first query)
    get_brain_graph()

    # 6. Start tick processor as a daemon thread
    tick_thread = threading.Thread(
        target=run_tick_processor,
        args=(simulator, rules_engine, ambiguous_queue),
        daemon=True,
        name="TickProcessor",
    )
    tick_thread.start()

    # 7. Print startup banner
    logger.startup([
        f"Multi-Step Agent  |  model: {LLM_MODEL_NAME}  |  tick: {TICK_INTERVAL_SECONDS}s",
        f"SKUs: {' '.join(SKU_IDS)}   Platforms: {' '.join(PLATFORMS)}",
        "",
        "[✓] Simulator started (50 rows pre-seeded per SKU-platform)",
        "[✓] Brain Agent pre-warmed",
        "[✓] Tick processor started",
    ])

    print("\nType a query or command. Enter \"quit\" to exit.\n")

    # 8. Block on the manager CLI (main thread)
    run_manager_cli(ambiguous_queue)


if __name__ == "__main__":
    main()
