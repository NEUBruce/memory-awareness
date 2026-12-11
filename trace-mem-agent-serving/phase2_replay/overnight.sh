#!/usr/bin/env bash
# Wait for a running stage, redo group D on dev with the fixed scheduler, then run
# everything else. Stops before the held-out runs if group D still loses tasks.
#   nohup bash phase2_replay/overnight.sh > phase2_all.log 2>&1 &
cd "$(dirname "$0")/.."
umask 002
while pgrep -f "phase2_replay/run.py" > /dev/null; do sleep 15; done
sleep 5
OLD=results/phase2_replay/dev/D_s0
BUG=results/phase2_replay_D_before_fix
if [ -d "$OLD" ] && [ ! -d "$BUG" ]; then mv "$OLD" "$BUG" && echo "[overnight] old group D run kept in $BUG"; fi
exec python3 phase2_replay/run.py all
