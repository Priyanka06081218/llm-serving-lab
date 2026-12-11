# LLM Serving Lab

**When does vLLM's Dynamic Speculative Decoding help, make no difference, or hurt?** A controlled benchmark on one NVIDIA A40 with Qwen3-8B and its EAGLE-3 speculator, vLLM 0.33.0. The rules were fixed before the runs; every raw file and checksum is in this repo.

**Status: benchmark done (December 2026).** Results in [F-006](FINDINGS.md), raw evidence in [`evidence/session-b/`](evidence/session-b/).

## The result in 60 seconds

![Median TPOT and TTFT by offered load for no speculation, static K=1, static K=3 and Dynamic SD, held-out workload](docs/heldout_latency.png)

On the held-out workload (rag, math reasoning, translation: task types the Dynamic SD settings were not tuned on), at three loads with three seeds each:

- **Dynamic SD nearly halves the time per output token.** Against no speculation, it cut median TPOT by 46 to 48%.
- **But the first token comes later.** Median TTFT went up 7 to 13% in every seed. That is past the 5% line fixed before the runs, so the verdict against no speculation is **HURTS** at all three loads. In absolute terms, at light load the first token took about 119 ms instead of 105 to 108 ms, while the whole response finished in about 2.5 s instead of 4.6 to 5.0 s.
- **Dynamic SD showed no clear difference from static K=3.** The load never reached the table's switch point (46 scheduled requests; at most 41 were in flight), so the policy never switched speculative depth. **Every recorded draft used K=3, so these results say nothing for or against the benefit of adapting K.**
- **36 of 36 measured runs, 8,640 requests, none failed.** That came after finding and fixing a keep-alive mismatch between vLLM's benchmark client and server, which had broken the first attempt ([F-007](FINDINGS.md)).

**Limits.** One GPU type, one model and speculator pair, at most 256 output tokens per request, loads up to 85% of the measured no-speculation throughput, three seeds. The profile workload (Session A) gave the same verdicts in-sample.

More: [experiment design](docs/experiment-design.md) · [F-006 results](FINDINGS.md) · [F-007 keep-alive](FINDINGS.md) · [Session B evidence](evidence/session-b/) · regenerate the chart with `python scripts/make_chart.py`

## What am I trying to find out?

Speculative decoding is a technique used by vLLM to speed up LLM generation. A smaller draft model predicts a few tokens, and the main model checks those predictions together. When the predictions are accepted, generation can be faster.

But there's a trade-off. Checking draft tokens also takes compute, so speculative decoding doesn't always improve performance, especially when the server is under heavy load.

Dynamic Speculative Decoding (Dynamic SD) in vLLM tries to handle this by changing K, the number of draft tokens, at every step. It counts how many requests the scheduler is running in that step and reads K from a lookup table that has to be written by hand. That count includes requests that are still processing their prompt, not only the ones already generating.

In this project, I want to understand how well that approach works under different serving conditions. When does it help, when does it make little difference, and when can it actually hurt performance?

## How I'll test it

The plan is to run controlled experiments and compare the results rather than assume one configuration is always better.

- **Serving engine:** vLLM, running on a single GPU.
- **Model:** Qwen3-8B with an EAGLE-3 draft model. A smoke test ran this pair once on one A40, so it works, but that alone does not make it the right choice for the full experiments.
- **Configurations:** Standard generation without speculation, fixed K=1, fixed K=3, and Dynamic SD.
- **Workloads:** One workload to build the Dynamic SD lookup table and another held-out workload to test how well it generalizes.
- **Traffic:** Controlled request arrival rates using `vllm bench serve`, including Poisson arrivals.
- **Metrics:** Time to first token (TTFT), time per output token, end-to-end latency, throughput, goodput under a latency target, GPU memory usage (how to measure it over time is not decided yet), and speculative-token acceptance rate.

### Keeping the comparison fair

Before evaluating Dynamic SD, I'll define the comparison rules and record them in the lab notebook.

- Build the lookup table using one workload, then evaluate it on a separate workload.
- Compare Dynamic SD against the best fixed configuration tested, rather than an idealized best-case setting.
- Define what counts as a performance regression before looking at the results, while accounting for measurement variability.
- Record the exact software versions, model revisions, configurations, and experiment outputs so the results can be reproduced.

The goal isn't to prove that Dynamic SD is faster. It's to find out where it works well, where it doesn't, and why.

## Current progress

| Stage | Status |
|---|---|
| Set up the repo and start the `FINDINGS.md` notebook | Done. Entries get added as I verify things |
| Read how vLLM picks K for Dynamic SD | Code reading done (F-003). The runtime check at concurrency 32 confirmed the prediction (F-003, result) |
| GPU feasibility test | Done on one A40 (F-001, F-002) |
| Validation session: scripts, baseline capacity, static K=3, F-003 test | Done (F-005). Single runs, so no conclusions about Dynamic SD yet. Raw files and checksums in [`evidence/session1/`](evidence/session1/) |
| Benchmark harness | Not started |
| Experiments and analysis | Not started |

## What is in this repo

| Path | What it does |
|---|---|
| [`FINDINGS.md`](FINDINGS.md) | The lab notebook. Each entry says what was found, how it was checked and what is still open |
| [`configs/experiment.yaml`](configs/experiment.yaml) | The planned experiment settings. The harness that will read it is not written yet |
| [`scripts/setup.sh`](scripts/setup.sh) | Prepares a fresh GPU pod: installs vLLM 0.33.0 with its benchmark extra, downloads the dataset (checked by checksum) and both models, and records the machine and versions |
| [`scripts/lib.sh`](scripts/lib.sh) | Shared shell helpers: start and stop the server, run one benchmark, keep a log of every command, and refuse new work after the session time limit |
| [`scripts/validate_gpu.sh`](scripts/validate_gpu.sh) | The steps of the first GPU session, run one at a time |
| [`scripts/v2_gate.sh`](scripts/v2_gate.sh) | The short check before the controlled benchmark: starts the four arms on Model Runner V2 and prints PASS, HOLD or FAIL for ten checks. Run on the A40 on 30 Nov 2026: all ten checks passed |
| [`scripts/gate_report.py`](scripts/gate_report.py) | Reads the evidence the gate saved and prints those verdicts. Has CPU tests |
| [`scripts/metrics_tool.py`](scripts/metrics_tool.py) | Reads the server's `/metrics` page: speculative-decoding counters, and the running and waiting request counts |
| [`scripts/summarize_bench.py`](scripts/summarize_bench.py) | Turns benchmark result files into one table, and checks whether two runs gave the same text |
| [`scripts/chat_check.py`](scripts/chat_check.py) | Checks that the server applies the chat template exactly once |
| [`scripts/check_prompt_lengths.py`](scripts/check_prompt_lengths.py) | Counts prompt tokens per category, on a laptop (F-004) |
| [`tests/`](tests/) | Checks for the Python tools and the command log. They run on a laptop |
| [`evidence/session1/`](evidence/session1/) | Raw files from the first GPU session, with checksums |
| [`evidence/gate-v2/`](evidence/gate-v2/) | Raw files from the V2 gate run on the A40, with checksums and a README |
| [`docs/`](docs/) | Smoke test notes, the prompt length output and the V2 gate checklist |

## Running a GPU session

This needs a RunPod pod with one A40 and a 100 GB container disk. The container disk is erased when the pod stops, so the results must be downloaded before the pod is stopped.

In the pod's terminal, type one line at a time:

```
cd /workspace
git clone https://github.com/Priyanka06081218/llm-serving-lab.git
cd llm-serving-lab
bash scripts/setup.sh
```

Setup took about 5 minutes in session 1. The V2 gate (`bash scripts/v2_gate.sh`, described in `docs/v2-gate-checklist.md`) passed on the A40 on 30 Nov 2026. Its raw files are in `evidence/gate-v2/`. Run the steps one at a time, and read each result before the next one. Run `bash scripts/validate_gpu.sh` with no step name to see the list. Every command a step runs is saved in `/workspace/logs/commands.log`, and the scripts refuse to start new work 3 hours after setup began. Every server starts with prefix caching off, a 2048-token budget and Model Runner V2, so all arms are treated the same. Session 1 ran with caching on and Model Runner V1. `LAB_PREFIX_CACHING=on` and `LAB_RUNNER=v1` bring that back. Model Runner V2 has now run all four arms on the A40 in the gate.

Before stopping the pod, stop the server and pack the results:

```
bash scripts/validate_gpu.sh stop
cd /workspace && tar czf session.tgz logs results && sha256sum session.tgz && ls -lh session.tgz
```

Download `session.tgz` through JupyterLab. In session 1 no link for it could be found on the Connect tab, but it was running: open `https://<pod-id>-8888.proxy.runpod.net/` (the terminal's address with 8888 in place of its port), go to the `workspace` folder, right-click the file and choose Download. If it asks for a token, `ps aux | grep -o 'token=[^ ]*'` on the pod prints it. On the Mac, `shasum -a 256 session.tgz` must print the same checksum as the pod did. Only then terminate the pod.

## Reading the results

Each benchmark run writes `results/validate/NAME.json` (vLLM's result format, with per-request details) and its console output to `logs/bench_NAME.log`.

`python scripts/summarize_bench.py FILE ...` prints one row per run:

| Column | Meaning |
|---|---|
| ok, fail | Requests that finished, and requests that failed |
| req/s, tok/s | Requests finished per second, and output tokens per second |
| TTFT50, TTFT99 | Time to first token in ms, median and 99th percentile (vLLM's numbers) |
| TPOT50, TPOT99 | Time per output token after the first, in ms (vLLM's numbers). Checking vLLM's exact formula under speculation is still an open item |
| len50, len95, max | Output length in tokens: median, 95th percentile and longest |
| cap% | Share of outputs that reached the output limit (256 tokens) |

`python scripts/summarize_bench.py --compare A.json B.json` counts how many prompts got identical text in two runs. At temperature 0, batching alone changed about half of the texts in session 1 (F-005), so a mismatch is not proof of a problem.

`python scripts/metrics_tool.py delta BEFORE.json AFTER.json` gives draft tokens per draft and the acceptance rate between two counter snapshots.

One run is not a result. FINDINGS says for each number what it shows and what it does not.

## Keeping track of findings

I'll document the investigation in [`FINDINGS.md`](FINDINGS.md). Each entry will separate what I've verified from what I suspect, what I tested, what happened, and what needs to be checked again upstream.

This is an ongoing experiment, so I'll update the README as the implementation and results develop.

## Checking the code

The helper scripts have tests that run on a laptop, with no GPU and no model download:

```
pip install -r requirements-dev.txt
python -m pytest tests
```

GitHub runs the same tests, plus shell and lint checks and the evidence checksums, on every push (`.github/workflows/checks.yml`). Anything that needs a GPU is run by hand, one step at a time, with `scripts/validate_gpu.sh`.
