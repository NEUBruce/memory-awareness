"""Start / stop llama-server (or the mock) and wait until it is healthy.

Configuration comes from environment variables so every script uses the same
server binary and model:

  LLAMA_SERVER   path to the llama-server binary
                 (default: ~/llama.cpp/build/bin/llama-server)
  MODEL          a local .gguf path, or a Hugging Face "repo:quant" for -hf
                 (default: Qwen/Qwen3-8B-GGUF:Q4_K_M)
  SERVER_EXTRA   extra flags appended verbatim
                 (default: "--reasoning off --no-context-shift"; set SERVER_EXTRA="" to drop them)
  MOCK=1         use mock/mock_llama_server.py instead (for testing without a GPU)
"""

import os
import shlex
import signal
import subprocess
import sys
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def server_cmd(ctx, np_, unified, port=8080, host="127.0.0.1"):
    if os.environ.get("MOCK") == "1":
        cmd = [sys.executable, os.path.join(ROOT, "mock", "mock_llama_server.py")]
    else:
        binary = os.path.expanduser(os.environ.get("LLAMA_SERVER", "~/llama.cpp/build/bin/llama-server"))
        model = os.path.expanduser(os.environ.get("MODEL", "Qwen/Qwen3-8B-GGUF:Q4_K_M"))
        cmd = [binary] + (["-m", model] if model.endswith(".gguf") else ["-hf", model])
        cmd += ["-ngl", "99", "--jinja", "--metrics"]
    cmd += ["-c", str(ctx), "-np", str(np_), "--kv-unified" if unified else "--no-kv-unified",
            "--host", host, "--port", str(port)]
    if os.environ.get("MOCK") != "1":
        cmd += shlex.split(os.environ.get("SERVER_EXTRA", "--reasoning off --no-context-shift"))
    return cmd


def http_ok(url, timeout=2.0):
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.status == 200
    except Exception:
        return False


def start_server(ctx, np_, unified, log_path, port=8080, ready_timeout=900):
    """Launch the server, wait for /health == 200. Returns the Popen handle."""
    os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
    cmd = server_cmd(ctx, np_, unified, port=port)
    log = open(log_path, "w")
    log.write("# " + " ".join(shlex.quote(c) for c in cmd) + "\n")
    log.flush()
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    t0 = time.time()
    while time.time() - t0 < ready_timeout:
        if proc.poll() is not None:
            log.close()
            tail = open(log_path).read()[-3000:]
            raise RuntimeError(f"server exited with code {proc.returncode}. Log tail:\n{tail}")
        if http_ok(f"http://127.0.0.1:{port}/health"):
            return proc
        time.sleep(1.0)
    stop_process(proc)
    raise RuntimeError(f"server not healthy after {ready_timeout}s, see {log_path}")


def start_python(script, args, log_path):
    os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
    log = open(log_path, "w")
    return subprocess.Popen([sys.executable, os.path.join(ROOT, script)] + [str(a) for a in args],
                            stdout=log, stderr=subprocess.STDOUT, start_new_session=True)


def wait_http(url, timeout=30):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if http_ok(url):
            return True
        time.sleep(0.2)
    return False


def stop_process(proc, timeout=30):
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except Exception:
        proc.terminate()
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except Exception:
            proc.kill()
        proc.wait()


def gpu_memory_used_mib():
    """Total used GPU memory via nvidia-smi, or None if unavailable (e.g. some MIG setups)."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout.strip().splitlines()
        vals = [float(x) for x in out if x.strip().replace(".", "", 1).isdigit()]
        return sum(vals) if vals else None
    except Exception:
        return None
