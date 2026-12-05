# A40 gate: can Model Runner V2 run all four arms?

Design approved 29 Nov 2026, with the thresholds below accepted. The script was written and tested on a laptop, then run on the A40 on 30 Nov 2026. The checks and thresholds below are the plan as agreed before that run. After the run we only changed tenses and added pointers to the result. The result is in the last section, "Result of the run on 30 Nov 2026".

This is a short check before the controlled benchmark. It decides one thing: can vLLM 0.33.0 run the no-speculation, static K=1, static K=3 and Dynamic SD arms on Model Runner V2 on the A40, with the settings we chose (prefix caching off, 2048-token budget)? It does not measure speed in any way we would report.

The log patterns below come from the vLLM 0.33.0 source and from the session 1 logs. They had not been checked against a real V2 log, because none existed yet. If a V2 log prints something different, the pattern in `scripts/gate_report.py` changes. That is a finding, not a failure of V2. On 30 Nov 2026 the report found what it looks for in the real V2 logs of all four arms (see the result section).

## How to run it

On the pod, after `bash scripts/setup.sh`, one step at a time:

```
bash scripts/v2_gate.sh off
bash scripts/v2_gate.sh k1
bash scripts/v2_gate.sh k3
bash scripts/v2_gate.sh dynamic
bash scripts/v2_gate.sh report
```

`bash scripts/v2_gate.sh all` runs the four arms in order and stops at the first FAIL or HOLD. Each arm step starts its server, saves the evidence, runs its benchmark, stops the server and prints the report. The script never switches runners by itself.

| Arm | Server name | Benchmark runs | Result files |
|---|---|---|---|
| off | `gate_off` | concurrency 8, 64 prompts | `gate_off_c08.json` |
| k1 | `gate_k1` | concurrency 8, 64 prompts | `gate_k1_c08.json` |
| k3 | `gate_k3` | concurrency 8, 64 prompts | `gate_k3_c08.json` |
| dynamic | `gate_dynamic` | concurrency 4 with 48 prompts, then concurrency 32 with 160 prompts | `gate_dynamic_c04.json`, `gate_dynamic_c32.json` |

Where the evidence goes:
- `results/v2gate/`: the benchmark result files. This folder is separate from the session 1 `results/validate/`.
- `logs/server_gate_<arm>.log`: the server's startup and run log.
- `logs/snap_gate_<arm>_<tag>_before.json` and `_after.json`: draft counters before and after each run on the speculative arms. They include the 8 warmup requests, as in F-003.
- `logs/gate_nvidia_<arm>_up.txt` and `_after.txt`: `nvidia-smi` once the server is up and after its run.
- `logs/gate_metrics_<arm>.txt`: the `/metrics` page after the run.
- `logs/gate_dataset.sha256`: the checksum of the benchmark prompts file.
- `logs/commands.log`: every server and benchmark command, as before.
- `logs/v2gate.log`: everything the script printed.

## What each outcome means

| Outcome | Next action |
|---|---|
| PASS | Accept the gate and prepare for the controlled benchmark. |
| HOLD | Investigate the specific discrepancy before interpreting any performance number. |
| FAIL | Preserve the evidence and diagnose the V2 problem before even considering the fallback. |

A check can also say NOT RUN, which means the arm that would produce its evidence has not been run yet. Exit codes of `gate_report.py` and the arm steps: 0 nothing wrong, 1 FAIL, 2 HOLD. When every check is fine but some arms are still to run, the report says "not finished" and the arm step still exits 0.

## The checks

### 1. Model Runner V2 is the runner
- **Pattern:** `Using V2 Model Runner` in each server log (vllm/v1/worker/gpu_worker.py, line 513).
- **PASS:** every log has it.
- **FAIL:** a log without it.
- **Careful:** `Initializing a V1 LLM engine (v0.33.0)` appears in every log. That is a fixed message from the engine core. It says nothing about the model runner.

### 2. Prefix caching is off
- **Pattern:** `enable_prefix_caching=False` in the config line (the line starting `Initializing a V1 LLM engine`). The saved `/metrics` page should show `vllm:prefix_cache_queries_total` as 0 or missing.
- **PASS:** `False` and no queries counted.
- **HOLD:** `False`, but the server counted prefix cache queries.
- **FAIL:** `True`. Look at `cache_flag` in `scripts/lib.sh` and the logged command.

### 3. Token budget is 2048
- **Pattern:** `'max_num_batched_tokens': 2048` in the `non-default args` line. On the speculative arms, vLLM also prints `max_num_scheduled_tokens is set to 2048`.
- **PASS:** 2048 in the arguments of all four, and in the scheduling line on the three speculative arms.
- **HOLD:** the scheduling line is missing on a speculative arm.
- **FAIL:** another value anywhere.
- **Known gap:** the no-speculation server does not print a resolved scheduling budget. The source says the scheduler falls back to the batched-token value (vllm/v1/core/sched/scheduler.py, line 139). The report says "unconfirmed" for that arm.

### 4. CUDA graph mode
- **Patterns:** `'cudagraph_mode': <CUDAGraphMode.X` in the config line. `Capturing CUDA graphs (PIECEWISE)` and `Capturing CUDA graphs (FULL)` (V2 names, vllm/v1/worker/gpu/cudagraph_utils.py, line 461; V1 printed `(mixed prefill-decode, PIECEWISE)` and `(decode, FULL)`, and the script reads both). The V1 override warning, `Overriding cudagraph_mode from`, must not appear.
- **PASS:** the same mode on all four arms, both PIECEWISE and FULL graphs captured on each, no override warning.
- **HOLD:** the modes differ between arms, or the same mode but different graphs captured, or both graph kinds are not captured everywhere. Do not compare speeds until this is understood and a common setting is chosen.
- **FAIL:** the override warning appears. That means the V1 path is active.

### 5. EAGLE-3 works on every speculative arm
- **Pattern:** `SpeculativeConfig(method='eagle3'` with `num_spec_tokens=1` (K=1) or `3` (K=3 and Dynamic SD) in the config line, and draft counters that moved during each run.
- **PASS:** the config matches, and each run shows more than 0 drafts and more than 0 accepted tokens.
- **FAIL:** another method or token count, or no drafts or no accepted tokens.

### 6. Dynamic SD at concurrency 4
- **Measure:** draft tokens per draft from the counters. With at most 4 requests no step reaches 17 requests, so every draft should use K=3. Session 1 gave exactly 3.00.
- **PASS:** at least 2.90. The line is a diagnostic one, accepted on 29 Nov.
- **HOLD:** below 2.90. Something other than the table may be limiting K. Look at K selection before anything else. This is not a verdict that V2 is broken.

### 7. Dynamic SD at concurrency 32
- **Measure:** draft tokens per draft. The limits are the F-003 ones, written down before the session 1 run and unchanged.
- **PASS:** below 1.5.
- **HOLD:** from 1.5 up to 2.5.
- **FAIL:** 2.5 or more. K is not following the table on V2.

### 8. No failed requests
- **Evidence:** the result files.
- **PASS:** zero failed requests, and the number of finished requests equals the number of prompts, in every run.
- **FAIL:** anything else, including a missing result file (the run stopped early).

### 9. Output consistency (recorded, not judged)
Only runs made in this gate, under the same configuration, are compared: the no-speculation, K=1 and K=3 runs at concurrency 8 with 64 prompts. Session 1 outputs are not used. They came from V1 with prefix caching on, so a comparison would mix three changes.
- **Which runs count as the same workload:** the benchmark commands in `logs/commands.log` are identical apart from the result file name (so the same prompts file, seed, concurrency, number of prompts and output limits), and the per-request input lengths match in order. The dataset checksum is recorded. Matching input lengths alone do not prove the prompts are identical, and the report says so. Together with the same command and the same file, they are strong evidence, not proof.
- **Runs made differently are recorded, not judged.** If a run differs (other concurrency, other prompts, other output limits), the report names the option that differs, says "not compared", and does not set its outputs against the others. A different workload is not evidence of an output problem. If no two runs were made the same way, or the commands are missing from the log, the check is NOT RUN, so the gate cannot be accepted until that is sorted out.
- **Recorded, with no threshold:** for each pair of comparable runs, how many outputs are identical, and the share of outputs cut at 256 tokens.
- **PASS:** nothing below is flagged among the comparable runs.
- **HOLD, never FAIL:** any output with zero tokens (in any run), or a share cut at 256 tokens that differs by more than 10 percentage points between comparable runs. The 10 points are my own diagnostic line. They are a reason to look, not a verdict.
- **Not a failure by itself:** a low text agreement. At temperature 0, batching alone changed about half of the texts in session 1.

### 10. GPU memory and resources
- **Patterns:** `GPU KV cache size: N tokens` and `Graph capturing finished in N secs, took X GiB` in the server log, `nvidia-smi` saved after the server came up. Session 1 had 169,568 tokens (no speculation), 149,104 (K=3) and 149,232 (Dynamic SD). It had no K=1 server.
- **PASS:** no `out of memory`, `OutOfMemory` or `Traceback` before the server's shutdown, both lines found, and no KV cache more than 10% below session 1 for that arm.
- **HOLD:** a KV cache more than 10% below session 1 (V2 may allocate differently, so this is a reason to look), or a line missing.
- **FAIL:** an out-of-memory error or a Traceback while the server was running. The Traceback vLLM prints while it shuts down is ignored, because the script stops each server at the end and session 1's logs have it too.
- **Not checked:** asynchronous scheduling. The startup line does not show whether V2 turns it on by default, and it could change timing. It is not part of the gate.

## What the gate does not do
- It does not change the experiment settings, `FINDINGS.md` or any session 1 evidence.
- It does not run a full benchmark, repeats or a concurrency sweep.
- It does not decide repeats, the harm rule, the traffic model, latency targets or the workload split.
- It does not stop a benchmark early when the startup checks already fail. That costs about a minute of pod time and keeps the code simple.

## Cost and time
This is an estimate from session 1 numbers. V2 had not been timed. The measured time is in the result section.
- Server start: session 1 took 100, 125 and 105 seconds to be ready. Four servers is about 7 to 9 minutes if V2 is similar.
- Benchmark runs: session 1 runs of this size took about 30 to 60 seconds each. Five runs is about 5 minutes.
- Setup on a fresh pod, and reading results between steps: the rest.
- Rough total: 30 to 45 minutes. At the list price in `lib.sh` ($0.59 per hour) that is about $0.30 to $0.45. The RunPod console shows the real bill.

## After the gate
Pack `logs` and `results`, download them, check the checksum on the Mac, and only then terminate the pod. The steps are in the README ("Running a GPU session"). The gate evidence goes into the repo as its own folder, like `evidence/session1/`.

## What was tested without a GPU
`tests/test_gate_report.py` feeds the report made-up evidence for every PASS, HOLD and FAIL path, and the real session 1 logs, which it must refuse (they ran V1). `tests/test_v2_gate_sh.py` runs the whole script against a stand-in `vllm`. None of that shows that real vLLM prints the lines the report looks for.

## Result of the run on 30 Nov 2026

**V2 compatibility validated.** All four arms ran on Model Runner V2 on one A40, and all ten checks passed. The detailed measurements are in [`evidence/gate-v2/README.md`](../evidence/gate-v2/README.md). The raw files are in `evidence/gate-v2/`, with checksums in `SHA256SUMS`.

**Performance findings pending.** The gate does not show whether Dynamic SD improves performance. That needs the controlled benchmark, which has not been run.

| # | Check | Result |
|---|---|---|
| 1 | Model Runner V2 is the runner | Pass on all four arms |
| 2 | Prefix caching is off | Pass |
| 3 | Token budget is 2048 | Pass. The no-speculation arm does not print its resolved scheduling budget, so for that arm it stays unconfirmed |
| 4 | CUDA graph mode | Pass. Same mode on all four arms, no override warning |
| 5 | EAGLE-3 works on every speculative arm | Pass |
| 6 | Dynamic SD at concurrency 4 | Pass (3.00 draft tokens per draft; the line is 2.90) |
| 7 | Dynamic SD at concurrency 32 | Pass (1.05; the line is 1.5) |
| 8 | No failed requests | Pass |
| 9 | Output consistency | Pass. Recorded, not judged |
| 10 | GPU memory and resources | Pass |

**Time and cost.** The script's session clock read 33 minutes at the end of the last arm. That clock counts from the start of setup, so the pod existed for longer than that (deploying, cloning, packing and downloading are outside it). The estimate was 30 to 45 minutes. At the list price of $0.59 per hour, the script's own estimate at that point was $0.33. That is the script's estimate and not the RunPod bill. The RunPod console has the real figures.

**Still open after the gate.** The no-speculation scheduling budget is unconfirmed, asynchronous scheduling was not checked, and the Dynamic SD KV cache is 4.8% larger than the K=3 cache for a reason we do not know. The README of the evidence folder lists these under "Known limits".
