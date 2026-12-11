"""Optional, reversible τ² tool-delay instrumentation without editing upstream.

Start with: TAU2_TOOL_DELAY_S=2 TAU2_TOOL_LOG=/tmp/tools.jsonl \
  python -m agentserve.tau2_entry run --domain airline ...

Patch only applies to this process. Verified against Environment.get_response
in amazon-agi/tau2-bench-verified; run tests after updating that dependency.
"""
from __future__ import annotations
import os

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
    from .instrumentation import wrap_tool_response, wrap_state_replay
    Environment.set_state = wrap_state_replay(Environment.set_state)
    Environment.get_response = wrap_tool_response(
        Environment.get_response, log_path=log_path, instance_id=instance,
        domain=os.getenv("TAU2_DOMAIN"), delay_s=delay_s,
    )


def apply_llm_timing():
    log_path = os.getenv("TAU2_LLM_LOG")
    if not log_path:
        return
    from tau2.utils import llm_utils
    from .instrumentation import wrap_completion
    llm_utils.completion = wrap_completion(
        llm_utils.completion, log_path=log_path,
        instance_id=os.getenv("TAU2_TOOL_INSTANCE"), domain=os.getenv("TAU2_DOMAIN"),
        agent_model=os.getenv("TAU2_AGENT_MODEL"), user_model=os.getenv("TAU2_USER_MODEL"),
    )


def main():
    runtime_log = os.getenv("TAU2_RUNTIME_LOG")
    if runtime_log:
        append_jsonl(runtime_log, {"task_instance_id": os.getenv("TAU2_TOOL_INSTANCE"),
                                  "domain": os.getenv("TAU2_DOMAIN"), "event": "entry", "epoch": epoch()})
    apply_delay()
    apply_llm_timing()
    from tau2.cli import main as tau_main
    if runtime_log:
        append_jsonl(runtime_log, {"task_instance_id": os.getenv("TAU2_TOOL_INSTANCE"),
                                  "domain": os.getenv("TAU2_DOMAIN"), "event": "cli_ready", "epoch": epoch()})
    tau_main()


if __name__ == "__main__":
    main()
