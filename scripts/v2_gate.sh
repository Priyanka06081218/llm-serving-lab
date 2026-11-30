#!/usr/bin/env bash
# v2_gate.sh - the short A40 check before the controlled benchmark: can vLLM 0.33.0
# run all four arms on Model Runner V2 with the settings we chose? It is not a
# benchmark. See docs/v2-gate-checklist.md for what each check looks for.
#
#   bash scripts/v2_gate.sh off        no-speculation server, one run
#   bash scripts/v2_gate.sh k1         static K=1 server, one run
#   bash scripts/v2_gate.sh k3         static K=3 server, one run
#   bash scripts/v2_gate.sh dynamic    Dynamic SD server, runs at concurrency 4 and 32
#   bash scripts/v2_gate.sh report     read the saved evidence and print every check
#   bash scripts/v2_gate.sh all        the four arms in order, stopping at the first
#                                      FAIL or HOLD
#
# Each arm step starts its server, saves the evidence, runs its benchmark, stops
# the server and prints the report. If a check FAILs or HOLDs, the script stops
# and keeps everything it saved. It never switches to another runner by itself.
# Evidence: $WORK/logs (server logs, snapshots, nvidia-smi, metrics page) and
# $WORK/results/v2gate (benchmark result files).

set -eo pipefail
WORK="${WORK:-/workspace}"
source "$WORK/vllm-env/bin/activate"
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/lib.sh"
# Separate folder, so nothing here mixes with the session 1 results.
RESULTS="$WORK/results/v2gate"
mkdir -p "$RESULTS"
exec > >(tee -a "$LOG_DIR/v2gate.log") 2>&1

PYTHON="${PYTHON:-python}"
METRICS="$PYTHON $HERE/metrics_tool.py"
REPORT="$PYTHON $HERE/gate_report.py"
FACTS="Model Runner|Overriding cudagraph|non-default args|max_num_batched|max_num_scheduled|prefix caching|cudagraph|Capturing CUDA graphs|Graph capturing|KV cache|speculat"

step="${1:-}"

# gate_run ARM CONCURRENCY PROMPTS: one benchmark run. On the speculative arms the
# draft counters are saved before and after, so the draft tokens per draft can be read.
gate_run() {
  local arm="$1" conc="$2" n="$3" tag name
  tag="c$(printf '%02d' "$conc")"
  name="gate_${arm}_${tag}"
  if [ "$arm" != off ]; then $METRICS snap "$LOG_DIR/snap_${name}_before.json"; fi
  run_bench "$name" "$conc" "$n" || return 1
  if [ "$arm" != off ]; then
    $METRICS snap "$LOG_DIR/snap_${name}_after.json"
    $METRICS delta "$LOG_DIR/snap_${name}_before.json" "$LOG_DIR/snap_${name}_after.json" \
      --label "$arm, concurrency $conc"
  fi
}

# gate_arm ARM: start the server, save the evidence, run, stop, report.
# Returns 0 when nothing is wrong (or other arms are still to run), 1 for FAIL, 2 for HOLD.
# A benchmark that did not finish shows up as a FAIL in the report (no result file).
gate_arm() {
  local arm="$1" spec=""
  case "$arm" in
    off) ;;
    k1) spec="$SPEC_K1" ;;
    k3) spec="$SPEC_K3" ;;
    dynamic) spec="$SPEC_DYNAMIC" ;;
    *) echo "Unknown arm '$arm'. Use off, k1, k3 or dynamic."; return 1 ;;
  esac
  echo "== Gate arm: $arm =="
  stop_server || true
  sha256sum "$DATA" > "$LOG_DIR/gate_dataset.sha256" 2>/dev/null || true

  local started=1
  if [ -n "$spec" ]; then
    start_server "gate_$arm" --speculative-config "$spec" || started=0
  else
    start_server "gate_$arm" || started=0
  fi
  grep -i -E "$FACTS" "$LOG_DIR/server_gate_${arm}.log" | head -60 || true

  if [ "$started" = 1 ]; then
    nvidia-smi > "$LOG_DIR/gate_nvidia_${arm}_up.txt" 2>&1 || true
    case "$arm" in
      dynamic) gate_run "$arm" 4 48 && gate_run "$arm" 32 160 || echo "A benchmark run stopped early. The report shows what is missing." ;;
      *) gate_run "$arm" 8 64 || echo "The benchmark run stopped early. The report shows what is missing." ;;
    esac
    nvidia-smi > "$LOG_DIR/gate_nvidia_${arm}_after.txt" 2>&1 || true
    curl -sf "localhost:${PORT}/metrics" > "$LOG_DIR/gate_metrics_${arm}.txt" || true
  else
    echo "The '$arm' server did not start. The log is saved. The report below will show what is missing."
  fi
  stop_server || true

  echo
  local code=0
  $REPORT || code=$?
  case "$code" in
    0 | 3) return 0 ;;
    *) return "$code" ;;
  esac
}

case "$step" in
  off | k1 | k3 | dynamic)
    rc=0
    gate_arm "$step" || rc=$?
    ;;

  report)
    rc=0
    $REPORT || rc=$?
    [ "$rc" = 3 ] && rc=0
    ;;

  all)
    rc=0
    for arm in off k1 k3 dynamic; do
      gate_arm "$arm" || rc=$?
      if [ "$rc" != 0 ]; then
        echo "Stopping after '$arm'. The evidence is saved. Nothing was switched."
        break
      fi
    done
    ;;

  *)
    sed -n '2,13p' "$0"
    exit 1
    ;;
esac
echo
session_clock
exit "${rc:-0}"
