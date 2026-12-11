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

## How I tested it

I ran a controlled experiment and compared the arms, rather than assuming one configuration is always better. The full rules are in [`docs/experiment-design.md`](docs/experiment-design.md), committed before any measured run.

- **Serving engine:** vLLM 0.33.0 with Model Runner V2, on one NVIDIA A40.
- **Model:** `Qwen/Qwen3-8B` with the EAGLE-3 draft model `RedHatAI/Qwen3-8B-speculator.eagle3`.
- **Arms:** no speculation, static K=1, static K=3, and Dynamic SD.
- **Workloads (Spec-Bench):** a profile workload (summarization and qa, plus eight small MT-bench categories such as coding and math) to build the Dynamic SD table and pick the best static K, and a held-out workload (rag, math_reasoning, translation) to test them. 240 prompts each.
- **Traffic:** open-loop Poisson arrivals with `vllm bench serve`, at 20%, 50% and 85% of the no-speculation throughput measured at 64 concurrent requests.
- **Metrics:** median time per output token (TPOT) decides the verdict, median time to first token (TTFT) is a guard, goodput and end-to-end latency are reported but not judged, and the server's draft counters show which K was used.

### Keeping the comparison fair

- The table and the best static K were chosen on the profile workload only (Session A). Session B read them unchanged from the committed `evidence/session-a/` and checked them against its checksums before running.
- Dynamic SD was compared against the best static K, not only against no speculation.
- What counts as helping or hurting was fixed before the runs. Dynamic SD HELPS only if its TPOT is more than 5% better in all three seeds and its TTFT is no more than 5% worse in any of them. It HURTS if its TPOT, or its TTFT, is more than 5% worse in all three seeds. Anything else is NO CLEAR DIFFERENCE. On the held-out workload, a result that straddles the line gets two more seeds. A run with failed requests is not judged.
- Every arm got a fresh server for each seed, and the arm order changed by seed.
- Software versions, model revisions, every command and the raw results are saved with checksums.

The goal wasn't to prove that Dynamic SD is faster. It was to find out where it works, where it doesn't, and why.

## Progress

| Stage | Status |
|---|---|
| Lab notebook ([`FINDINGS.md`](FINDINGS.md)) | Ongoing. F-001 to F-007 |
| How vLLM picks K for Dynamic SD | Code reading and a runtime check (F-003) |
| GPU feasibility and first validation session | Done (F-001, F-002, F-005). Evidence in [`evidence/session1/`](evidence/session1/) |
| Model Runner V2 check | Passed on the A40, 30 Nov 2026. Evidence in [`evidence/gate-v2/`](evidence/gate-v2/) |
| Experiment design and benchmark harness | Done, with CPU tests. [`docs/experiment-design.md`](docs/experiment-design.md) |
| Session A, attempt 1 | Stopped by its own rule after connection failures (F-007). Kept as diagnostic evidence only: [`evidence/session-a-attempt1/`](evidence/session-a-attempt1/) |
| Keep-alive fix | Reproduced on a CPU and fixed (F-007). [`tools/keepalive_repro/`](tools/keepalive_repro/) |
| Session A (profile workload) | Done, 9 Dec 2026. [`evidence/session-a/`](evidence/session-a/) |
| Session B (held-out workload) | Done, 10 Dec 2026. [`evidence/session-b/`](evidence/session-b/). Results in F-006 |
| Chart | Done. [`docs/heldout_latency.png`](docs/heldout_latency.png), made by `scripts/make_chart.py` |
| Short technical write-up | In progress |

## What is in this repo

| Path | What it does |
|---|---|
| [`FINDINGS.md`](FINDINGS.md) | The lab notebook. Each entry says what was found, how it was checked and what is still open |
| [`docs/experiment-design.md`](docs/experiment-design.md) | The rules of the experiment, fixed before the runs, with dated changes at the end |
| [`configs/experiment.yaml`](configs/experiment.yaml) | The experiment settings in one file. Tests check that the scripts use the same values |
| [`configs/prompt_files.sha256`](configs/prompt_files.sha256) | Checksums of the per-seed prompt files, so every pod builds the same prompts |
| [`scripts/run_session.py`](scripts/run_session.py) | Runs Session A or B on the pod, step by step: preflight, capacity, sweep, table, measured runs, best K, verdicts, escalation, packing |
| [`scripts/bench_plan.py`](scripts/bench_plan.py) | Plans the exact server and benchmark commands and their order. Runs nothing |
| [`scripts/select_policy.py`](scripts/select_policy.py) | Builds the Dynamic SD table and picks the best static K from Session A's runs |
| [`scripts/verdicts.py`](scripts/verdicts.py) | Applies the verdict rules: HELPS, HURTS, NO CLEAR DIFFERENCE, or more seeds needed |
| [`scripts/make_prompt_files.py`](scripts/make_prompt_files.py) | Builds the per-seed prompt files from the pinned dataset and checks their checksums |
| [`scripts/make_chart.py`](scripts/make_chart.py) | Draws the held-out latency chart from the committed Session B evidence |
| [`scripts/setup.sh`](scripts/setup.sh) | Prepares a fresh pod: vLLM 0.33.0 with its benchmark extra, the dataset (checked by checksum), both models, and a record of the machine |
| [`scripts/lib.sh`](scripts/lib.sh) | Shared shell helpers: start and stop servers (keep-alive 75 s, F-007), run one benchmark, log every command, and refuse new work after the session time limit |
| [`scripts/metrics_tool.py`](scripts/metrics_tool.py) | Reads the server's `/metrics` page: draft counters, and running and waiting requests |
| [`scripts/summarize_bench.py`](scripts/summarize_bench.py) | Turns benchmark result files into one table, and checks whether two runs gave the same text |
| [`scripts/v2_gate.sh`](scripts/v2_gate.sh), [`scripts/gate_report.py`](scripts/gate_report.py) | The Model Runner V2 check run before the benchmark, and its report |
| [`scripts/validate_gpu.sh`](scripts/validate_gpu.sh), [`scripts/chat_check.py`](scripts/chat_check.py), [`scripts/check_prompt_lengths.py`](scripts/check_prompt_lengths.py) | Tools from the first validation session (F-004, F-005) |
| [`tools/keepalive_repro/`](tools/keepalive_repro/) | Reproduces the keep-alive failures on a CPU, without vLLM (F-007) |
| [`tests/`](tests/) | CPU tests for the scripts. No GPU or model download needed |
| [`evidence/`](evidence/) | Raw files with checksums: `session1`, `gate-v2`, `session-a-attempt1`, `session-a`, `session-b`. Each later folder has a README |
| [`docs/`](docs/) | The experiment design, the chart, the V2 gate checklist, smoke test notes and prompt lengths |

## Running a GPU session

This needs a RunPod pod with one A40 and a 100 GB container disk. The container disk is erased when the pod is terminated, so download the results first.

In the pod's terminal:

```
cd /workspace
git clone https://github.com/Priyanka06081218/llm-serving-lab.git
cd llm-serving-lab
bash scripts/setup.sh
source /workspace/vllm-env/bin/activate
nohup python scripts/run_session.py session a > /workspace/logs/session_a.log 2>&1 &
tail -f /workspace/logs/session_a.log
```

`nohup … &` keeps the session running after the browser or laptop closes; Ctrl-C only stops `tail`. Session A took about 2.6 hours on the A40 and Session B about 1.5 hours, plus about 15 minutes of setup.

Session B (`session b`) needs Session A's evidence committed first: its preflight checks that the repo is clean and that `evidence/session-a/` matches its checksums, and stops if not. Each step can also be run on its own, for example `python scripts/run_session.py capacity heldout`; the list is at the top of `scripts/run_session.py`. The scripts refuse new runs 3 hours after the session clock starts. That is a time limit, not a spending limit: the budget is checked by hand in the RunPod console.

At the end the log prints the archive name and its SHA-256. Download it through JupyterLab: `echo "https://${RUNPOD_POD_ID}-8888.proxy.runpod.net/"` prints the address, and `ps aux | grep -o 'token=[^ ]*'` prints the token if it asks. On the Mac, `shasum -a 256` must print the same checksum. Only then terminate the pod (terminate, not stop).

## Reading the results

Start with the README in each evidence folder. It gives the verdicts, the numbers behind them and how to check the files. Inside each folder:

- `decisions/` holds what the session decided: capacity and rates, the Dynamic SD table, the best static K, and the verdicts with every run's medians.
- `results/controlled/<workload>/` holds vLLM's own result file for every run, with per-request details.
- `logs/` holds every command, each server's log, the draft counters per run and the machine details.

`python scripts/summarize_bench.py FILE ...` prints one table from result files, and `python scripts/make_chart.py` redraws the chart from the committed evidence.

## Checking the code

The scripts have tests that run on a laptop, with no GPU and no model download:

```
pip install -r requirements-dev.txt
python -m pytest tests
```

GitHub runs the same tests, plus shell and lint checks, on every push (`.github/workflows/checks.yml`). It also checks every evidence folder against its `SHA256SUMS`, and fails if a folder has no checksum list or any listed file is missing or changed. To check one folder by hand: `shasum -a 256 -c SHA256SUMS` inside it.
