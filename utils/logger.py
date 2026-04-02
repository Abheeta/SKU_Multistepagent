import io
import os
import sys
import threading

# Ensure stdout handles Unicode on Windows (UTF-8 mode)
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
elif sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

# Agent name constants
AGENT_BRAIN    = "BRAIN AGENT"
AGENT_ANALYSIS = "DATA ANALYSIS"
AGENT_REPRICE  = "REPRICING"
AGENT_ADSPEND  = "AD SPEND"
AGENT_APPROVAL = "APPROVAL"

# Check NO_COLOR once at import time
_NO_COLOR = os.environ.get("NO_COLOR", "0") == "1"

# ANSI color codes
_RESET  = "" if _NO_COLOR else "\033[0m"
_BOLD   = "" if _NO_COLOR else "\033[1m"
_RED    = "" if _NO_COLOR else "\033[31m"
_GREEN  = "" if _NO_COLOR else "\033[32m"
_YELLOW = "" if _NO_COLOR else "\033[33m"
_BLUE   = "" if _NO_COLOR else "\033[34m"
_MAGENTA= "" if _NO_COLOR else "\033[35m"
_CYAN   = "" if _NO_COLOR else "\033[36m"
_WHITE  = "" if _NO_COLOR else "\033[37m"

_AGENT_COLOR = {
    AGENT_BRAIN:    _BOLD + _WHITE,
    AGENT_ANALYSIS: _CYAN,
    AGENT_REPRICE:  _BLUE,
    AGENT_ADSPEND:  _MAGENTA,
    AGENT_APPROVAL: _YELLOW,
}

_SYM_START = f"{_WHITE}▶{_RESET}"
_SYM_DONE  = f"{_GREEN}✓{_RESET}"
_SYM_ERROR = f"{_RED}✗{_RESET}"

_RULES_PREFIX = f"{_YELLOW}[RULES ENGINE]{_RESET}"


def _agent_label(agent: str) -> str:
    color = _AGENT_COLOR.get(agent, "")
    return f"{color}[{agent}]{_RESET}"


# Depth → indent prefix for start/done/error
_DEPTH_PREFIX = {
    0: "",
    1: "  ├─ ",
}

# Depth prefix for step() calls
_STEP_PREFIX = {
    1: "  │     · ",
    2: "  │     · ",
}


class AgentLogger:
    def __init__(self):
        self._lock = threading.Lock()

    def _print(self, *args, **kwargs):
        with self._lock:
            print(*args, **kwargs)

    def tick(self, n: int) -> None:
        label = f" TICK #{n} "
        total_width = 70
        dash_count = total_width - len(label)
        left = dash_count // 2
        right = dash_count - left
        line = "─" * left + label + "─" * right
        self._print(line)

    def tick_summary(self, results: list[dict], queue_size: int) -> None:
        """Print an aggregated summary of one tick's rule evaluation results.

        Args:
            results:    List of result dicts returned by RulesEngine.evaluate().
            queue_size: Current depth of the ambiguous trigger queue after this tick.
        """
        total   = len(results)
        hr_hits = [r for r in results if r["hr"]]
        ar_hits = [r for r in results if r["ar"]]
        clean   = total - len(hr_hits) - len(ar_hits)

        with self._lock:
            # Counts line
            print(
                f"  {_GREEN}{clean}{_RESET} clean  "
                f"{_RED}{len(hr_hits)}{_RESET} HR fired  "
                f"{_YELLOW}{len(ar_hits)}{_RESET} AR queued  "
                f"(queue depth: {queue_size})"
            )
            # HR detail lines
            for r in hr_hits:
                hr = r["hr"]
                status = f"{_GREEN}✓{_RESET}" if hr["success"] else f"{_RED}✗{_RESET}"
                params = hr.get("action_params", {})
                detail = ""
                if hr["action_type"] == "reprice":
                    detail = f"  →  reprice to ${params.get('new_price', '?'):.2f}"
                elif hr["action_type"] == "pause_campaign":
                    detail = "  →  pause campaign"
                print(f"  {_RULES_PREFIX} {hr['rule_id']}  {r['sku_id']} / {r['platform']}{detail}  {status}")
            # AR detail lines
            for r in ar_hits:
                ar = r["ar"]
                print(f"  {_RULES_PREFIX} {ar['rule_id']}  {r['sku_id']} / {r['platform']}  →  queued  {_YELLOW}▶{_RESET}")

    def startup(self, lines: list) -> None:
        border = "━" * 70
        self._print(border)
        for line in lines:
            self._print(f"  {line}")
        self._print(border)

    def rule(self, event: str, rule_id: str, sku_id: str, platform: str, detail: str) -> None:
        self._print(f"{_RULES_PREFIX} {rule_id} {event:<9} {sku_id} / {platform}  →  {detail}")

    def start(self, agent: str, msg: str, depth: int = 0) -> None:
        prefix = _DEPTH_PREFIX.get(depth, "  ├─ ")
        self._print(f"{prefix}{_agent_label(agent)} {_SYM_START}  {msg}")

    def done(self, agent: str, msg: str, depth: int = 0) -> None:
        prefix = _DEPTH_PREFIX.get(depth, "  ├─ ")
        self._print(f"{prefix}{_agent_label(agent)} {_SYM_DONE}  {msg}")

    def error(self, agent: str, msg: str, depth: int = 0) -> None:
        prefix = _DEPTH_PREFIX.get(depth, "  ├─ ")
        self._print(f"{prefix}{_agent_label(agent)} {_SYM_ERROR}  {msg}")

    def step(self, msg: str, depth: int = 1) -> None:
        prefix = _STEP_PREFIX.get(depth, "  │     · ")
        self._print(f"{prefix}{msg}")

    def approval_box(self, plan: str, reasoning: str, evidence: str, actions: str) -> None:
        inner_width = 64  # inner content width (between ║ and ║)
        top    = "  │   ╔" + "═" * 22 + " APPROVAL REQUIRED " + "═" * 23 + "╗"
        bottom = "  │   ╚" + "═" * 64 + "╝"

        def row(label: str, value: str) -> str:
            content = f"  {label:<10}{value}"
            # Pad to inner_width
            padded = content.ljust(inner_width)
            return f"  │   ║  {padded}  ║"

        lines = [
            "",
            top,
            row("Plan:",     plan),
            row("Reason:",   reasoning),
            row("Evidence:", evidence),
            row("Actions:",  actions),
            bottom,
            "",
        ]
        with self._lock:
            for line in lines:
                print(line)

    def brain_start(self, mode: str, detail: str) -> None:
        self._print(f"{_agent_label(AGENT_BRAIN)} {_SYM_START}  {mode} | {detail}")

    def brain_done(self, msg: str) -> None:
        self._print(f"\n{_agent_label(AGENT_BRAIN)} {_SYM_DONE}  {msg}")

    def brain_error(self, msg: str) -> None:
        self._print(f"\n{_agent_label(AGENT_BRAIN)} {_SYM_ERROR}  {msg}")

    def manager_prompt(self) -> str:
        with self._lock:
            print()
            sys.stdout.write("[Manager] > ")
            sys.stdout.flush()
        return input()

    def approval_prompt(self, attempt: int, max_attempts: int) -> str:
        with self._lock:
            sys.stdout.write(f"  │   [Manager approval] approve / reject / ask  (attempt {attempt}/{max_attempts}) > ")
            sys.stdout.flush()
        return input()


# Module-level singleton
logger = AgentLogger()
