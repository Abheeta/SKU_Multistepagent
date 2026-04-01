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
# Tick processor
# ---------------------------------------------------------------------------

def run_tick_processor(
    sim,
    rules_engine: RulesEngine,
    ambiguous_queue: queue.Queue,
) -> None:
    """Daemon thread: sleep → evaluate latest rows → drain ambiguous queue."""
    tick_counter = 0
    while True:
        time.sleep(TICK_INTERVAL_SECONDS)
        tick_counter += 1
        logger.tick(tick_counter)

        # Evaluate the latest row for every SKU-platform pair
        for sku_id in SKU_IDS:
            for platform in PLATFORMS:
                row = sim.get_latest(sku_id, platform)
                if row is not None:
                    rules_engine.evaluate(row)

        # Drain the ambiguous queue sequentially (one Brain Agent call at a time)
        while not ambiguous_queue.empty():
            try:
                trigger = ambiguous_queue.get_nowait()
            except queue.Empty:
                break
            invoke_brain_agent(trigger)
            ambiguous_queue.task_done()


# ---------------------------------------------------------------------------
# Manager CLI
# ---------------------------------------------------------------------------

def run_manager_cli() -> None:
    """Main-thread loop: read manager input, route to Brain Agent, print result."""
    while True:
        query = logger.manager_prompt()
        if not query:
            continue
        if query.strip().lower() == "quit":
            break
        trigger = {
            "mode": "manager",
            "natural_language_query": query.strip(),
        }
        result = invoke_brain_agent(trigger)
        # brain_done() already printed inside invoke_brain_agent; nothing more to do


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

    # 5. Start tick processor as a daemon thread
    tick_thread = threading.Thread(
        target=run_tick_processor,
        args=(simulator, rules_engine, ambiguous_queue),
        daemon=True,
        name="TickProcessor",
    )
    tick_thread.start()

    # 6. Pre-warm the Brain Agent graph (forces LLM init before first query)
    get_brain_graph()

    # 7. Print startup banner
    logger.startup([
        f"Multi-Step Agent  |  model: {LLM_MODEL_NAME}  |  tick: {TICK_INTERVAL_SECONDS}s",
        f"SKUs: {' '.join(SKU_IDS)}   Platforms: {' '.join(PLATFORMS)}",
        "",
        "[✓] Simulator started",
        "[✓] Brain Agent pre-warmed",
        "[✓] Tick processor started",
    ])

    print("\nType a query or command. Enter \"quit\" to exit.\n")

    # 8. Block on the manager CLI (main thread)
    run_manager_cli()


if __name__ == "__main__":
    main()
