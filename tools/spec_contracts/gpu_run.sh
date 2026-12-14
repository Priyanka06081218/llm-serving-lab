#!/usr/bin/env bash
# gpu_run.sh - the whole contract run on one GPU pod, with its stop rules.
# Run from the repo folder:   VLLM_COMMIT=<full commit> bash tools/spec_contracts/gpu_run.sh
#
# Order: install and verify the pinned vLLM wheel; then three servers one after another
# (no speculation first, as the control; then static K=3; then Dynamic SD), running the
# checker against each; then pack everything with checksums.
#
# Exit codes:
#   0  completed, no new failure          1  completed, K=3 or Dynamic SD had a new failure
#   3  pinned wheel not installed/verified 4  a server failed to start twice
#   5  the control had a new failure       6  a phase was due after DEADLINE_MIN (default 80)
#   7  hard stop: HARD_STOP_SEC (default 85 min) passed; the running step was killed
# Every exit after the install packs what exists (the checker writes raw evidence line
# by line, so a killed run keeps it). This script cannot terminate the pod: that needs a
# RunPod API key. Terminate it by hand in the RunPod console after downloading.
#
# Why the steps run in the background: bash only runs a signal handler between
# commands, so a long foreground step would delay the hard stop until it finished.
# A step started with `&` and waited on with `wait` is interrupted at once.
#
# Dry run without a GPU: DRY_RUN=1 SERVE="python3 tools/spec_contracts/fake_server.py" bash ...
set -u

MODEL="${MODEL:-Qwen/Qwen3-8B}"
PORT=8000
OUT="${OUT:-/workspace/contracts}"
DEADLINE_MIN="${DEADLINE_MIN:-80}"
HARD_STOP_SEC="${HARD_STOP_SEC:-5100}"
READY_TIMEOUT="${READY_TIMEOUT:-900}"
PRICE_PER_HOUR="${PRICE_PER_HOUR:-0.59}"
SERVE="${SERVE:-vllm serve}"
DRY_RUN="${DRY_RUN:-0}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
START=$(date +%s)
COMMON=(--max-model-len 4096 --gpu-memory-utilization 0.90 --max-num-seqs 64
        --max-num-batched-tokens 2048 --no-enable-prefix-caching --port "$PORT")
EAGLE='"model":"RedHatAI/Qwen3-8B-speculator.eagle3","method":"eagle3","num_speculative_tokens":3'
SERVER_PID=""
STEP_PID=""
WATCHDOG=""

# Status messages always go to the script's own output (fd 3), even when the hard stop
# fires while a step's output is redirected into a report file.
exec 3>&1
say() { echo >&3 "[$(( ($(date +%s) - START) / 60 )) min, about \$$(awk -v s="$START" -v n="$(date +%s)" -v p="$PRICE_PER_HOUR" 'BEGIN{printf "%.2f", (n-s)/3600*p}')] $*"; }

step() {  # run one long command so that the hard stop can interrupt it
  "$@" &
  STEP_PID=$!
  wait "$STEP_PID"
  local s=$?
  STEP_PID=""
  return "$s"
}

stop_server() {
  [ -n "$SERVER_PID" ] || return 0
  kill "$SERVER_PID" 2>/dev/null
  for _ in $(seq 60); do kill -0 "$SERVER_PID" 2>/dev/null || break; sleep 1; done
  kill -9 "$SERVER_PID" 2>/dev/null
  wait "$SERVER_PID" 2>/dev/null
  SERVER_PID=""
  if command -v nvidia-smi >/dev/null; then
    for _ in $(seq 60); do
      used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -dc '0-9')
      [ "${used:-0}" -lt 1000 ] && break
      sleep 2
    done
  fi
}

pack() {
  stop_server
  local name
  name="contracts_$(date -u +%Y%m%dT%H%M%SZ).tgz"
  (cd "$(dirname "$OUT")" && tar czf "$name" "$(basename "$OUT")" && sha256sum "$name") | tee "$OUT.sha256" >&3
  say "Packed $(dirname "$OUT")/$name. Download it, check the sha256 on your computer, then TERMINATE the pod."
}

finish() {
  if [ -n "$WATCHDOG" ]; then pkill -P "$WATCHDOG" 2>/dev/null; kill "$WATCHDOG" 2>/dev/null; fi
  pack
  exit "$1"
}

on_hard_stop() {
  trap - TERM
  say "Hard stop after $HARD_STOP_SEC seconds: killing the running step and the server."
  [ -n "$STEP_PID" ] && kill "$STEP_PID" 2>/dev/null && wait "$STEP_PID" 2>/dev/null
  WATCHDOG=""
  finish 7
}

guard() {
  if (( ($(date +%s) - START) / 60 >= DEADLINE_MIN )); then
    say "Time limit of $DEADLINE_MIN minutes reached before '$1'. Not starting it."
    finish 6
  fi
}

start_server() {  # start_server NAME [extra args...]; two tries
  local name=$1; shift
  for try in 1 2; do
    say "Starting server '$name' (try $try)."
    # shellcheck disable=SC2086  # SERVE may hold a command and its arguments
    VLLM_HTTP_TIMEOUT_KEEP_ALIVE=75 $SERVE "$MODEL" "${COMMON[@]}" "$@" > "$OUT/server_$name.log" 2>&1 &
    SERVER_PID=$!
    for _ in $(seq "$READY_TIMEOUT"); do
      if curl -sf --max-time 5 "http://localhost:$PORT/health" >/dev/null; then
        say "Server '$name' is up."; return 0
      fi
      kill -0 "$SERVER_PID" 2>/dev/null || break
      sleep 1
    done
    say "Server '$name' did not come up. Last log lines:"; tail -5 "$OUT/server_$name.log" >&3
    stop_server
  done
  finish 4
}

check() {  # check NAME MAX_K [run.py options...]; returns the checker's exit status
  local name=$1 max_k=$2; shift 2
  step python "$HERE/run.py" --base-url "http://localhost:$PORT" --model "$MODEL" --server "$name" \
    --max-k "$max_k" --out "$OUT/$name" "$@" > "$OUT/report_$name.txt" 2>&1
  local s=$?
  cat "$OUT/report_$name.txt"
  return "$s"
}

mkdir -p "$OUT"
trap on_hard_stop TERM
( sleep "$HARD_STOP_SEC" && kill -TERM $$ ) &
WATCHDOG=$!

if [ "$DRY_RUN" != 1 ]; then
  : "${VLLM_COMMIT:?set VLLM_COMMIT to the full 40-character commit}"
  say "Installing vLLM $VLLM_COMMIT."
  # vLLM's nightly index publishes no hashes, so pin-wheel hashes our own download and
  # records it in $OUT/wheel_provenance.json; uv then refuses any file that does not match.
  step python "$HERE/install_check.py" pin-wheel "$VLLM_COMMIT" "$OUT" > "$OUT/vllm-requirement.txt" || finish 3
  step uv pip install -r "$OUT/vllm-requirement.txt" --torch-backend=auto > "$OUT/install.log" 2>&1 \
    || { tail -20 "$OUT/install.log"; finish 3; }
  step python "$HERE/install_check.py" verify "$VLLM_COMMIT" > "$OUT/install_check.txt" 2>&1
  status=$?
  cat "$OUT/install_check.txt"
  [ "$status" = 0 ] || finish 3
fi

guard "off"
start_server off
check off 0
status=$?
stop_server
if [ "$status" != 0 ]; then
  say "The control (no speculation) has new failures. Stopping before the speculative servers."
  finish 5
fi

guard "k3"
start_server k3 --per-request-spec-decode-metrics detailed --speculative-config "{$EAGLE}"
check k3 3
worst=$?
stop_server

guard "dynamic"
start_server dynamic --per-request-spec-decode-metrics detailed \
  --speculative-config "{$EAGLE,\"num_speculative_tokens_per_batch_size\":[[1,8,3],[9,64,1]]}"
check dynamic 3 --k-tiers 3,1,9
s=$?
[ "$s" -gt "$worst" ] && worst=$s
finish "$worst"
