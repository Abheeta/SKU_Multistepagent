"""main.py — Entry point.

Wires all singletons together, starts the simulator and tick processor threads,
and runs the manager CLI on the main thread.

Threading model
---------------
  * DataSimulator._run_loop()  (daemon) — generates rows every TICK_INTERVAL_SECONDS
  * run_tick_processor()       (daemon) — reads latest rows, evaluates rules, drains queue
  * _ar_worker()               (daemon) — processes ambiguous-rule triggers sequentially
  * _stdin_reader()            (daemon) — reads raw stdin lines into stdin_q
  * Manager query threads      (daemon) — one per manager query, short-lived
  * Main thread                         — routing loop: dispatches stdin_q lines to
                                          approval gate or brain agent
"""

import queue
import sys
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
# Tick logic
# ---------------------------------------------------------------------------

def _do_tick(
    tick_counter: int,
    sim,
    rules_engine: RulesEngine,
    ambiguous_queue: queue.Queue,
) -> None:
    logger.tick(tick_counter)
    results = []
    for sku_id in SKU_IDS:
        for platform in PLATFORMS:
            row = sim.get_latest(sku_id, platform)
            if row is not None:
                results.append(rules_engine.evaluate(row))
    logger.tick_summary(results, queue_size=ambiguous_queue.qsize())


# ---------------------------------------------------------------------------
# Tick processor thread
# ---------------------------------------------------------------------------

def run_tick_processor(
    sim,
    rules_engine: RulesEngine,
    ambiguous_queue: queue.Queue,
) -> None:
    tick_counter = 0
    tick_counter += 1
    _do_tick(tick_counter, sim, rules_engine, ambiguous_queue)
    while True:
        time.sleep(TICK_INTERVAL_SECONDS)
        tick_counter += 1
        _do_tick(tick_counter, sim, rules_engine, ambiguous_queue)


# ---------------------------------------------------------------------------
# AR worker thread
# ---------------------------------------------------------------------------

def _ar_worker(ambiguous_queue: queue.Queue) -> None:
    """Daemon thread: process AR triggers one at a time."""
    while True:
        trigger = ambiguous_queue.get()
        logger.rule(
            event="PROCESSING",
            rule_id=trigger.get("rule_id", ""),
            sku_id=trigger.get("sku_id", ""),
            platform=trigger.get("platform", ""),
            detail="→ Brain Agent",
        )
        invoke_brain_agent(trigger)
        ambiguous_queue.task_done()


# ---------------------------------------------------------------------------
# Stdin reader thread
# ---------------------------------------------------------------------------

def _stdin_reader(stdin_q: queue.Queue) -> None:
    """Daemon thread: read raw lines from stdin into stdin_q.

    Using sys.stdin.readline() instead of input() so we never block the
    routing loop and avoid interleaved input() calls from multiple threads.
    """
    while True:
        try:
            line = sys.stdin.readline()
        except Exception:
            break
        if not line:          # EOF
            stdin_q.put(None)
            break
        stdin_q.put(line.rstrip("\n"))


# ---------------------------------------------------------------------------
# Manager CLI — routing loop
# ---------------------------------------------------------------------------

def run_manager_cli(ambiguous_queue: queue.Queue) -> None:
    """Main-thread routing loop.

    Reads stdin via a dedicated thread and routes each line to either:
      * the pending approval gate (if an AR is waiting for approve/reject), or
      * the brain agent (manager query mode).

    The approval box and prompt are displayed here — on the main thread —
    so they never race with the stdin reader. AR triggers are processed on
    _ar_worker, which blocks in run_approval() until we call provide_response().
    """
    from agents.approval_agent import get_pending, provide_response

    stdin_q: queue.Queue = queue.Queue()
    threading.Thread(target=_stdin_reader, args=(stdin_q,), daemon=True, name="StdinReader").start()
    threading.Thread(target=_ar_worker, args=(ambiguous_queue,), daemon=True, name="ARWorker").start()

    # Track what's currently shown so we only reprint prompts on changes.
    _shown: dict = {"approval_attempt": -1, "manager": False}

    def _refresh_prompt() -> None:
        pending = get_pending()
        if pending is not None:
            if _shown["approval_attempt"] != pending.attempt:
                # Show the full approval box + prompt (only once per attempt).
                logger.approval_box(
                    plan=pending.plan,
                    reasoning=pending.reasoning,
                    evidence=pending.evidence,
                    actions=pending.actions,
                )
                logger.print_approval_prompt(pending.attempt, pending.max_attempts)
                _shown["approval_attempt"] = pending.attempt
                _shown["manager"] = False
        else:
            if not _shown["manager"]:
                logger.print_manager_prompt()
                _shown["manager"] = True
                _shown["approval_attempt"] = -1

    _refresh_prompt()

    while True:
        try:
            line = stdin_q.get(timeout=0.15)
        except queue.Empty:
            _refresh_prompt()
            continue

        if line is None:          # EOF — treat as quit
            break
        if line.strip().lower() == "quit":
            break

        # Reset shown state; we'll reprint the right prompt after handling.
        _shown["manager"] = False
        _shown["approval_attempt"] = -1

        pending = get_pending()
        if pending is not None:
            # Deliver the manager's response to the waiting AR thread.
            provide_response(line)
            # Brief pause so the AR thread can log its result before we reprint.
            time.sleep(0.1)
            _refresh_prompt()
        elif line.strip():
            # Run as a manager query in a background thread so the routing
            # loop stays responsive if another AR arrives mid-query.
            def _run_query(q: str) -> None:
                invoke_brain_agent({"mode": "manager", "natural_language_query": q})
                _shown["manager"] = False   # trigger prompt reprint after output
            threading.Thread(
                target=_run_query,
                args=(line.strip(),),
                daemon=True,
                name="ManagerQuery",
            ).start()
        else:
            _refresh_prompt()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    load_dotenv()

    ambiguous_queue: queue.Queue = queue.Queue()
    rules_engine = RulesEngine(repricing_api, ad_spend_api, ambiguous_queue)
    simulator.start()
    get_brain_graph()

    tick_thread = threading.Thread(
        target=run_tick_processor,
        args=(simulator, rules_engine, ambiguous_queue),
        daemon=True,
        name="TickProcessor",
    )
    tick_thread.start()

    logger.startup([
        f"Multi-Step Agent  |  model: {LLM_MODEL_NAME}  |  tick: {TICK_INTERVAL_SECONDS}s",
        f"SKUs: {' '.join(SKU_IDS)}   Platforms: {' '.join(PLATFORMS)}",
        "",
        "[✓] Simulator started (50 rows pre-seeded per SKU-platform)",
        "[✓] Brain Agent pre-warmed",
        "[✓] Tick processor started",
    ])

    print("\nType a query or command. Enter \"quit\" to exit.\n")

    run_manager_cli(ambiguous_queue)


if __name__ == "__main__":
    main()
