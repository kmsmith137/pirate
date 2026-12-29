#!/bin/bash
#
# Start a pipeline, make its sifter hang just as the data stops, and verify that
# every process notices and exits with an error.
#
# Usage:  check-stuck-sifter.sh PLANFILE LOGDIR [MAX_WAIT_SEC]
#
#   PLANFILE      as for launch-pipeline.sh, with processes named sifter and
#                 xengine, and e.g. server, grouper, rpc_status
#   LOGDIR        a new directory, for the logs
#   MAX_WAIT_SEC  how long the processes may take to exit (default 15; the
#                 sifter client's timeout, constants::sifter_timeout_ms, is 5 s)
#
# check-cascade.sh stops the sifter while data is flowing, and then the server
# fails at its next message to the sifter. Here there is no next message: the
# sifter is frozen (SIGSTOP), so that a message is stuck, and the fake X-engine
# is killed at once (SIGKILL), so that no more data arrives. A server or grouper
# process that only checks for errors when it sends something would stay up
# forever, without printing anything. (With check-cascade.sh, that depends on
# which process happens to exit first.)
#
# Prints each remaining process's exit time and its last error line. Read the
# errors: the server's (or, with a separate grouper, the grouper's) should say
# that a message was not delivered to the sifter.
#
# Exit status: 0 if every process exited within MAX_WAIT_SEC, and printed an
# error after the freeze; 1 otherwise, or if the pipeline didn't start; 2 on
# usage error.

set -u

PLAN=${1:-}
LOG=${2:-}
MAX_WAIT=${3:-15}

if [ -z "$PLAN" ] || [ -z "$LOG" ]; then
    echo "usage: $0 PLANFILE LOGDIR [MAX_WAIT_SEC]" >&2
    exit 2
fi
[ -e "$LOG" ] && { echo "$0: $LOG exists: use a new directory" >&2; exit 2; }

ERR_PAT='RuntimeError|details = '

# running NAME -> 0 if the process exists and is not a zombie
running() {
    local st
    st=$(awk '{print $3}' "/proc/$(cat "$LOG/$1.pid")/stat" 2>/dev/null) || return 1
    [ -n "$st" ] && [ "$st" != "Z" ]
}

# On any exit, leave nothing running. SIGKILL only for what ignores SIGINT.
cleanup() {
    local pf p i
    for pf in "$LOG"/*.pid; do
        [ -e "$pf" ] || continue
        p=$(cat "$pf")
        kill -CONT "$p" 2>/dev/null
        kill -INT "$p" 2>/dev/null
    done
    for i in $(seq 20); do
        kill -0 "$LAUNCHER" 2>/dev/null || return
        sleep 0.5
    done
    for pf in "$LOG"/*.pid; do kill -KILL "$(cat "$pf")" 2>/dev/null; done
}

setsid "$(dirname "$0")/launch-pipeline.sh" "$PLAN" "$LOG" > /dev/null 2>&1 < /dev/null &
LAUNCHER=$!
trap cleanup EXIT

until grep -qE 'ALL READY|STARTUP FAILED' "$LOG/supervisor.log" 2>/dev/null; do
    kill -0 "$LAUNCHER" 2>/dev/null || { echo "ERROR: launch-pipeline.sh exited"; exit 1; }
    sleep 0.5
done
if ! grep -q 'ALL READY' "$LOG/supervisor.log"; then
    cat "$LOG/supervisor.log"
    exit 1
fi
sleep 3     # let data flow

for n in sifter xengine; do
    [ -e "$LOG/$n.pid" ] && running "$n" || { echo "ERROR: no running process named '$n'"; exit 1; }
done

names=()
declare -A base
for pf in "$LOG"/*.pid; do
    n=$(basename "$pf" .pid)
    [ "$n" = sifter ] || [ "$n" = xengine ] && continue
    running "$n" || { echo "ERROR: $n exited before the test"; exit 1; }
    names+=("$n")
    base[$n]=$(wc -l < "$LOG/$n.log")
done
[ ${#names[@]} -gt 0 ] || { echo "ERROR: nothing to check"; exit 1; }

kill -STOP "$(cat "$LOG/sifter.pid")"
kill -KILL "$(cat "$LOG/xengine.pid")"
t0=$(date +%s%N)
echo "froze the sifter and killed the fake X-engine at $(date +%H:%M:%S)"

declare -A exited
for ((tick = 0; tick < MAX_WAIT * 5; tick++)); do
    left=0
    for n in "${names[@]}"; do
        [ -n "${exited[$n]:-}" ] && continue
        if running "$n"; then
            left=$((left + 1))
        else
            exited[$n]=$(awk "BEGIN{printf \"%.1f\", ($(date +%s%N) - $t0) / 1e9}")
        fi
    done
    [ $left -eq 0 ] && break
    sleep 0.2
done

rc=0
for n in "${names[@]}"; do
    err=$(tail -n +$((base[$n] + 1)) "$LOG/$n.log" | grep -E "$ERR_PAT" | tail -1 | sed 's/^[[:space:]]*//')
    if [ -z "${exited[$n]:-}" ]; then
        echo "  FAIL  $n: STILL ALIVE after ${MAX_WAIT}s ${err:+($err)}"
        rc=1
    elif [ -z "$err" ]; then
        echo "  FAIL  $n: exited after ${exited[$n]}s, without printing an error"
        rc=1
    else
        echo "  ok    $n: exited after ${exited[$n]}s: $err"
    fi
done

[ $rc -eq 0 ] && echo "RESULT: PASS" || echo "RESULT: FAIL"
exit $rc
