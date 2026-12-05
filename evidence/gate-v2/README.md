# V2 gate: raw evidence from the A40 run

**In short.** On 30 November 2026 we ran a short check on one A40 GPU. The question was: can vLLM 0.33.0 run all four experiment setups on its newer engine ("Model Runner V2"), with the settings we chose? The answer is yes. All ten checks passed.

This folder holds the raw files behind that answer. It holds no speed results. Nothing here says which setup is faster.

The pass rules were written before the run. They are in `docs/v2-gate-checklist.md`.

## The words used here

- **vLLM**: the server that runs the language model (Qwen3-8B).
- **Model Runner V2**: the newer engine part of vLLM that runs the model on the GPU at each step. Session 1 used the older one (V1).
- **Speculative decoding (EAGLE-3)**: a small "draft" model guesses the next few tokens. The big model then checks the guesses in one go.
- **K**: how many tokens the draft model guesses each time.
- **Dynamic SD**: K changes with how busy the server is. Here the table is: up to 16 requests at once gives K=3, and 17 to 64 gives K=1. This table is a throwaway one, used only for this check.
- **Arm**: one server setup in the experiment.
- **Concurrency**: how many requests are in flight at the same time.
- **Prefix caching**: reusing work for prompts that start the same way. It is off in every arm.
- **Draft tokens per draft**: how many tokens the draft model was asked for each time. For K=3 it should be 3.00. For Dynamic SD it shows which K the server really used.

## Why this check was needed

In session 1 the Dynamic SD server was forced into a different CUDA graph mode than the other setups. A speed comparison would then have mixed two changes. Model Runner V2 can use the same graph mode on all four arms. Before paying for the real benchmark, we checked that this works and that the arms really behave as intended.

## What was run

Four servers, started one after another, each with a short benchmark run:

| Arm | Speculation | Benchmark runs |
|---|---|---|
| off | none | concurrency 8, 64 prompts |
| k1 | EAGLE-3, K=1 | concurrency 8, 64 prompts |
| k3 | EAGLE-3, K=3 | concurrency 8, 64 prompts |
| dynamic | EAGLE-3, Dynamic SD table | concurrency 4 with 48 prompts, then concurrency 32 with 160 prompts |

Every arm used the same settings, except for the speculation:

- Model Runner V2 (`VLLM_USE_V2_MODEL_RUNNER=1`)
- prefix caching off
- token budget 2048 (`--max-num-batched-tokens 2048`)
- at most 64 requests at once, model length 4096, GPU memory use 0.90

The exact commands are in `logs/commands.log`.

## What the gate found

| Arm | Runner | CUDA graph mode | KV cache (tokens) | Draft tokens per draft |
|---|---|---|---|---|
| off | V2 | FULL_AND_PIECEWISE | 169,504 | not used |
| k1 | V2 | FULL_AND_PIECEWISE | 149,072 | 1.00 |
| k3 | V2 | FULL_AND_PIECEWISE | 147,248 | 3.00 |
| dynamic | V2 | FULL_AND_PIECEWISE | 154,352 | 3.00 at concurrency 4, 1.05 at concurrency 32 |

The draft counts include the benchmark's warmup requests.

The two Dynamic SD numbers are the main result. At concurrency 4 the server stayed on K=3. At concurrency 32 it dropped to about K=1. Session 1 on V1 gave the same two numbers (3.00 and 1.05). So Dynamic SD follows its table on V2, and now runs in the same graph mode as the other arms.

### The ten checks

| # | Check | Result |
|---|---|---|
| 1 | The runner is V2 | Pass on all four arms |
| 2 | Prefix caching is off | Pass. The servers counted 0 prefix queries |
| 3 | The token budget is 2048 | Pass. The no-speculation arm never prints its resolved scheduling budget, so for that arm it stays unconfirmed |
| 4 | Same CUDA graph mode on every arm | Pass. No override warning appeared |
| 5 | EAGLE-3 works on the speculative arms | Pass |
| 6 | Dynamic SD at concurrency 4 uses K=3 | Pass (3.00; the line is 2.90) |
| 7 | Dynamic SD at concurrency 32 drops to a smaller K | Pass (1.05; the line is 1.5) |
| 8 | No failed requests | Pass. Every request in every run finished |
| 9 | Outputs are recorded (not judged) | Recorded: 41% of outputs were cut at 256 tokens in all three runs. Identical text between runs: 44 to 52% |
| 10 | No memory problems | Pass. No out-of-memory errors. KV cache not more than 10% below session 1 |

The full report is the last block of `logs/v2gate.log`. Look for the last "V2 gate report." heading. The block ends with "Result: PASS".

## What this does NOT show

- Which arm is faster or slower. Each arm was run once, on a small number of prompts.
- Whether V2 is faster or slower than V1.
- How much the results change from run to run. We have no measure of that yet.

## The files

| Path | What it is |
|---|---|
| `results/v2gate/gate_<arm>_cNN.json` | The benchmark result of each run |
| `logs/bench_gate_*.log` | The console output of each benchmark run |
| `logs/server_gate_<arm>.log` | The server log of each arm |
| `logs/snap_gate_<arm>_cNN_before.json` and `_after.json` | Draft counters before and after each run |
| `logs/gate_metrics_<arm>.txt` | The server's metrics page after the run |
| `logs/gate_nvidia_<arm>_up.txt` and `_after.txt` | `nvidia-smi` once the server was up, and after its run |
| `logs/gate_dataset.sha256` | The checksum of the prompts file |
| `logs/v2gate.log` | Everything the gate script printed, including the report |
| `logs/commands.log` | Every server and benchmark command |
| `logs/setup.log`, `env.txt`, `pip-freeze.txt`, `model-revisions.txt` | The pod setup and the exact software and model versions |
| `logs/session_start` | A time stamp the scripts use for the cost line |
| `SHA256SUMS` | Checksums of every file in `logs` and `results` |

## Where it ran

- Date: 30 November 2026 (UTC). The validation script's session clock recorded approximately 33 minutes from the start of setup through the end of the final validation arm. This does not represent the full pod runtime. The script's estimated GPU cost is based on the configured list price; actual charges should be verified in the RunPod console.
- GPU: one NVIDIA A40 (46,068 MiB) on RunPod. Driver 595.112.07, CUDA 13.2.
- Software: vLLM 0.33.0, torch 2.14.0+cu132, transformers 5.20.2, Python 3.12.3. These are the same versions as session 1.
- Code: repo commit 39240f4 (the full hash is in `logs/env.txt`).
- Models: Qwen/Qwen3-8B and RedHatAI/Qwen3-8B-speculator.eagle3. Same revisions as session 1 (listed in `logs/model-revisions.txt`).

## How to check the files

From this folder:

```
shasum -a 256 -c SHA256SUMS
```

Every line should say OK. The archive that was downloaded from the pod was `session.tgz`. Its SHA-256 is:

```
0eda7fc7a8dc9e37abef323b35960acfcd6d6b3df6d4b24a7e47ba33b3119987
```

The archive itself is not in the repo.

## Known limits and open points

- **One run per arm.** Do not read the speed numbers in the logs as findings.
- **The no-speculation scheduling budget is unconfirmed.** Its 2048 comes from the command line only.
- **Asynchronous scheduling was not checked.** It could change timing, and the startup log does not show whether V2 turns it on.
- **The KV cache differs between two arms, and the cause is unknown.** The Dynamic SD cache (154,352 tokens) is 4.8% larger than the K=3 cache (147,248). Both allow at most 3 draft tokens, and their graph memory is about the same (0.62 and 0.61 GiB). In session 1 the two differed by 0.1%. The cache is far from full at our loads, so this probably does not matter. That is not checked.
- **Text agreement between arms is low (44 to 52%).** At temperature 0, batching alone changed about half the texts in session 1. This is recorded, not judged.
- **The benchmark tool's "Peak concurrent requests" is unreliable.** It read 12 to 13 at a limit of 8, and 44 at a limit of 32.
- **The log patterns in `scripts/gate_report.py` were first written from the vLLM source.** This run is the first time they were matched against real V2 logs.
