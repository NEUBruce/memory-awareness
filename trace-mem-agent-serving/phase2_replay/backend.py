"""Start llama-server for Phase 2 (reuses common/serverctl.py)."""

import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from common import serverctl  # noqa: E402

TEAM = os.path.expanduser(os.environ.get("TEAM", "~/teams/option-1-group-20"))
POOL, SLOTS = 32768, 16
# what Phase 1 used
PHASE1_FLAGS = "--reasoning off --no-context-shift -t 8 -tb 8"
# Phase 2, all groups: idle slots stay in the KV pool, and slots can be erased
PHASE2_FLAGS = PHASE1_FLAGS + " --cache-ram 0 --slot-save-path {tmp}"


def is_mock():
    return os.environ.get("MOCK") == "1"


def set_defaults():
    """New DataHub terminals do not always read ~/.bashrc, so fill in the team paths."""
    for var, path in (("LLAMA_SERVER", "llama.cpp/build/bin/llama-server"),
                      ("MODEL", "models/Qwen3-8B-Q4_K_M.gguf")):
        p = os.path.join(TEAM, path)
        if not os.environ.get(var) and os.path.exists(p):
            os.environ[var] = p


def preflight(port):
    set_defaults()
    if serverctl.http_ok(f"http://127.0.0.1:{port}/health"):
        sys.exit(f"Something is already running on port {port}. Stop it first:  pkill -f llama-server")
    if is_mock():
        return
    for var in ("LLAMA_SERVER", "MODEL"):
        p = os.path.expanduser(os.environ.get(var, ""))
        if not os.path.exists(p):
            sys.exit(f"{var} not found ({p or 'not set'}). Expected it under {TEAM}.")


def start(log_path, port=8080, flags="phase2"):
    tmp = tempfile.mkdtemp(prefix="slots_")
    os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
    if is_mock():
        extra = ["--slot-save-path", tmp] if flags == "phase2" else []
        proc = serverctl.start_python("phase2_replay/mock_server.py", ["-c", POOL, "-np", SLOTS, "--port", port] + extra,
                                      log_path)
        if not serverctl.wait_http(f"http://127.0.0.1:{port}/health", 20):
            serverctl.stop_process(proc)
            raise RuntimeError(f"mock server did not start, see {log_path}")
        return proc
    os.environ["SERVER_EXTRA"] = (PHASE2_FLAGS if flags == "phase2" else PHASE1_FLAGS).format(tmp=tmp)
    return serverctl.start_server(POOL, SLOTS, True, log_path, port=port)
