#!/usr/bin/env bash
set -euo pipefail
phase2_run=$(dirname "$(realpath "$0")")
phase2_marker=$(mktemp "$phase2_run/.resume-start.XXXXXX")
trap 'rm -f -- "$phase2_marker"' EXIT
for phase2_retry in 0 1 2; do
  touch "$phase2_marker"
  if bash "$phase2_run/run.sh"; then
    exit 0
  fi
  if [[ "$phase2_retry" == 2 || ! "$phase2_run/status.json" -nt "$phase2_marker" ]] ||
    ! python - "$phase2_run/status.json" <<'PY'
import json
import sys
status = json.load(open(sys.argv[1]))
sys.exit(not (status.get("status") == "failed" and status.get("error") == "[Errno 98] Address already in use"))
PY
  then
    exit 1
  fi
  printf 'Port unavailable between conditions; retrying after 65 seconds.\n'
  sleep 65
done
