"""Optional, reversible τ² tool-delay instrumentation without editing upstream.

Start with: TAU2_TOOL_DELAY_S=2 TAU2_TOOL_LOG=/tmp/tools.jsonl \
  python -m agentserve.tau2_entry run --domain airline ...

Patch only applies to this process. Verified against Environment.get_response
in amazon-agi/tau2-bench-verified; run tests after updating that dependency.
"""
from __future__ import annotations
import os
import sys
import time
from pathlib import Path

from .common import append_jsonl, epoch


def apply_delay():
    delay_s = float(os.getenv("TAU2_TOOL_DELAY_S", "0"))
    log_path = os.getenv("TAU2_TOOL_LOG")
    instance = os.getenv("TAU2_TOOL_INSTANCE")
    if delay_s < 0:
        raise ValueError("TAU2_TOOL_DELAY_S cannot be negative")
    if not delay_s and not log_path:
        return
    from tau2.environment.environment import Environment
    original = Environment.get_response

    def wrapped(self, message):
        requestor = str(getattr(message, "requestor", "")).lower()
        is_agent_tool = requestor.endswith("assistant") or requestor.endswith("agent")
        start = time.perf_counter()
        if delay_s and is_agent_tool:
            time.sleep(delay_s)
        try:
            return original(self, message)
        finally:
            if log_path:
                append_jsonl(Path(log_path), {
                    "task_instance_id": instance,
                    "epoch": epoch(),
                    "tool_name": str(getattr(message, "name", "unknown")),
                    "requestor": requestor,
                    "controlled_delay_s": delay_s if is_agent_tool else 0,
                    "tool_wall_s": round(time.perf_counter()-start, 6),
                })

    Environment.get_response = wrapped


def main():
    apply_delay()
    from tau2.cli import main as tau_main
    tau_main()


if __name__ == "__main__":
    main()
