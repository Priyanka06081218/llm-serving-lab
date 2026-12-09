# Experiment design (written before the controlled runs)

**Status.** Written on 7 December 2026, before any controlled benchmark run. Every rule below was agreed before we saw any result from these runs. If something has to change later, the change goes in "Changes after this commit" at the end, with the date and the reason. The original text stays.

Two items were open in the first draft: the escalation scope and the budget. Both were settled on 7 December 2026, before this document was committed.

## 1. The question

Does choosing the speculation depth at run time (Dynamic SD) beat a single fixed depth, and is it safe compared with no speculation, under light, moderate and heavy load, on tasks it was not tuned on?

This design does not ask when Dynamic SD should switch speculation off completely (K=0). That is outside this experiment.

## 2. What stays the same in every run

- vLLM 0.33.0, Model Runner V2 (`VLLM_USE_V2_MODEL_RUNNER=1`), on one NVIDIA A40.
- Qwen/Qwen3-8B (revision b968826d9c46dd6066d109eabc6255188de91218) with RedHatAI/Qwen3-8B-speculator.eagle3 (revision 08610ffa01dd9f16731fe8f627b85905b6aa51c4).
- Server: prefix caching off, `--max-num-batched-tokens 2048`, `--max-num-seqs 64`, `--max-model-len 4096`, `--gpu-memory-utilization 0.90`.
- Requests: temperature 0, thinking off (`chat_template_kwargs: {"enable_thinking": false}`), answers capped at 256 tokens, 8 warmup requests before each measured run.
- These are the settings the V2 gate passed with on 30 Nov 2026 (`evidence/gate-v2/`).

## 3. The four arms

| Arm | Speculation |
|---|---|
| off | none |
| k1 | EAGLE-3, K=1 |
| k3 | EAGLE-3, K=3 |
| dynamic | EAGLE-3, K chosen per step from a table built on the profile workload (section 6). The table may only use K=1 and K=3 |

The arms differ only in the speculative config.

## 4. The two workloads

Both come from Spec-Bench (`question.jsonl`, SHA-256 4b6d33e79484f9841c487ee87d1cf6aa8c6066f61d5d482ff09e5a007fafdf04). The split is by task category, so no prompt is in both.

| Workload | Categories | Prompts |
|---|---|---|
| profile | summarization, qa, and the eight MT-bench categories (coding, extraction, humanities, math, reasoning, roleplay, stem, writing) | 240 |
| held-out | rag, math_reasoning, translation | 240 |

This is a **task-disjoint** split, not a length-matched one. Each side has one long-prompt category (summarization and rag), but the answer lengths differ: translation answers are very short (median 23 tokens in session 1) and math_reasoning answers are long. So if the result changes between workloads, we cannot say that task type alone caused it.

The profile workload is used to build the Dynamic SD table and to choose the best static K. The held-out workload is used only to test them. Held-out data is also used to measure its own capacity (section 7), which sets the arrival rates for every arm alike. It is never used to choose or change the table or the static K.

## 5. Seeds and prompt order

Each run uses all 240 prompts of its workload. The seed changes the order of the prompts and the arrival times.

**A problem with the pinned benchmark.** In vLLM 0.33.0, `vllm bench serve --seed` does not reach the Spec-Bench loader. The loader is built without a seed (`vllm/benchmarks/datasets/datasets.py`, the `spec_bench` entry near line 2290), so it always shuffles with its default seed of 0. Changing `--seed` changes the arrival times but not the prompt order. This was fixed upstream in PR #68859 (merged 20 Nov 2026), which is not part of 0.33.0. Session 1 and the V2 gate used seed 0 only, so they are not affected.

**What we do instead.**

1. A small script builds one prompt file per workload and seed. It takes the workload's prompts in file order and shuffles them with `random.Random(seed).shuffle`.
2. Files are made for seeds 0 to 4 (seeds 3 and 4 only for escalation, section 9). That is 10 files.
3. Each file's SHA-256 is recorded before the runs.
4. Runs pass `--disable-shuffle`, so the loader keeps the file's order exactly, and `--seed <seed>`, which still sets the arrival times.
5. For a given workload and seed, all four arms use the same file and the same `--seed`.

A CPU test in the harness checks two things before any GPU run: that the same seed gives the same prompt order and the same arrival times, and that different seeds give different ones.

## 6. How the Dynamic SD table is built (profile workload only)

**Data.** Closed-loop runs on the profile workload with the seed 0 file, for K=1 and K=3, at concurrency 1, 2, 4, 8, 16, 32 and 64 (`--max-concurrency c`, `--request-rate inf`). Number of prompts at concurrency c: min(240, max(32, 4c)). So 32 prompts at concurrency 1 to 8, then 64, 128 and 240.

**Choice at each level.** Let r = median TPOT of K=3 divided by median TPOT of K=1. Choose K=3 if r < 0.95. Otherwise choose K=1.

**From levels to ranges.** Walk the levels in order. Where the choice changes between two neighbouring levels a and b, the boundary is m = floor(sqrt(a × b)). The range with a's choice ends at m, and the range with b's choice starts at m + 1. Neighbouring ranges with the same K are merged. The first range starts at 1 and the last ends at 64.

Example: choices 3, 3, 3, 3, 3, 1, 1 give sqrt(16 × 32) = 22.6, so the table is `[[1,22,3],[23,64,1]]`.

**Server setting.** `num_speculative_tokens` is set to the largest K in the table.

**If the choices go back and forth** between neighbouring levels, the rule is still applied as written. We record it as a sign that the table may be noisy.

**If sweep data is missing.** If any sweep run fails, has a failed request, stops early or gives no valid median TPOT, table building stops. No table is built from incomplete data, and the builder never fills a gap with K=1. The run's files are kept and the cause is found first. Any rerun is recorded with its reason.

**Known gap.** The sweep holds the number of requests in flight fixed. In 0.33.0 the table is looked up by the number of requests scheduled in each step (F-003), and that can differ from the number in flight during prefill steps.

The table is written to a file and its checksum is recorded before any open-loop run.

## 7. Traffic and rates

- Open-loop arrivals: `--request-rate <rate> --burstiness 1.0`, with no `--max-concurrency`. In 0.33.0, combining a request rate with `--max-concurrency` can lower the real arrival rate when the server falls behind.
- vLLM draws exponential gaps and then rescales them so the run takes exactly (prompts ÷ rate) seconds. So arrivals are close to Poisson, with a fixed total duration.
- **Capacity C.** At the start of each workload phase, one no-speculation run with the seed 0 file, 240 prompts, `--max-concurrency 64`, `--request-rate inf`. C is its request throughput (requests per second). C is a calibration value from a closed-loop run, not proof of the server's true maximum.
- **Rates:** 0.20 C, 0.50 C and 0.85 C, each rounded to the nearest 0.1 request/s (halves round up), with a minimum of 0.1.
- The rates are fixed once C is measured. They are the same for every arm and seed within that workload. They are not changed after any speculative run.

## 8. Order of work

**Session A (profile).** Setup, then the capacity run, then the table sweep. The table is frozen. Then the 36 open-loop runs, then the best static K is chosen (section 10) and frozen. The frozen table and the chosen K are committed to the repo before Session B.

**Session B (held-out).** Setup, then the capacity run, then the 36 open-loop runs, then any escalation runs.

**Servers and order.** One fresh server per arm per seed. On each server the rates run light, then moderate, then heavy. The order of arms rotates by seed:

| Seed | Arm order |
|---|---|
| 0 | off, k1, k3, dynamic |
| 1 | k1, k3, dynamic, off |
| 2 | k3, dynamic, off, k1 |

Three rounds cannot put every arm in every position. The rate order is also always light to heavy. Both orders are recorded, and possible order effects are named as limitations.

## 9. Verdicts: when Dynamic SD helps or hurts

**References.** (1) off. (2) The best static K from section 10.

**Metrics.** Primary: median TPOT of the run. Guard: median TTFT of the run.

**Paired differences.** For each seed s: d(s) = (Dynamic SD value − reference value) ÷ reference value. A positive d means Dynamic SD is slower. A run counts as one observation. Requests inside one run are not independent repeats.

**One verdict per workload × rate × reference.**

At 3 seeds:

| Verdict | Rule |
|---|---|
| HURTS | all 3 TPOT differences > +5%, or all 3 TTFT differences > +5% |
| HELPS | all 3 TPOT differences < −5%, and all 3 TTFT differences ≤ +5% |
| NO CLEAR DIFFERENCE | anything else |

**Escalation.** A condition with no clear verdict is escalated if it straddles a line. "Straddle" means that, on one metric, at least one difference is beyond the line and at least one is not. The lines are +5% or −5% for TPOT, and +5% for TTFT. Escalation runs seeds 3 and 4 for Dynamic SD and that reference only, at that rate only, each on a fresh server.

At 5 seeds:

| Verdict | Rule |
|---|---|
| HURTS | on TPOT or on TTFT: at least 4 of 5 differences > +5% and their mean > +5% |
| HELPS | at least 4 of 5 TPOT differences < −5% and their mean < −5%, and at least 4 of 5 TTFT differences ≤ +5% and their mean ≤ +5% |
| NO CLEAR DIFFERENCE | anything else |

**Escalation scope: held-out conditions only.** Every profile condition uses exactly 3 seeds, whatever its results look like. Profile verdicts are in-sample, because the table was built on that workload, and are used for policy selection and description.

**Failed requests in measured open-loop runs.** A workload × rate × reference condition is eligible for a HELPS, HURTS or NO CLEAR DIFFERENCE verdict only if every request in every run used for that comparison succeeded.

If any request fails, the condition is labelled NOT JUDGED — FAILED REQUESTS. This is an eligibility status, not a fourth performance verdict. Such a condition is not escalated.

All measured results are kept and reported: the arm, seed, failed-request count, failure type, offered load and the metrics of the successful requests. Failed requests are never silently left out, and the latency of the successful requests alone is never read as evidence of an improvement.

A genuine overload failure stays part of the evidence. It is not rerun to get a better result. If a separately identified infrastructure or benchmark fault requires replacement runs, the reason is written down and the original data is kept.

One isolated failure does not end the GPU session. Repeated failures, out-of-memory errors or an unstable server mean stopping and finding the cause before any further runs.

The profile sweep that builds the Dynamic SD table keeps its stricter rule (section 6): failed or incomplete sweep data blocks the table.

**Words used.** A verdict is always one of HELPS, HURTS or NO CLEAR DIFFERENCE. The only other label is NOT JUDGED — FAILED REQUESTS (below), which means no verdict was given.

**What these rules are.** They are a fixed, descriptive decision rule, not a significance test. They do not give a 95% confidence level. Escalated conditions are marked as escalated. NO CLEAR DIFFERENCE does not show the two are equivalent or that turning speculation on is safe. Every run's number is reported, not only the verdict.

**Headline.** The held-out verdicts. Profile verdicts are reported as in-sample. The held-out verdicts show whether a policy chosen on one workload mix still works on a different mix. They cannot show which difference between the two workloads (task type or answer length) causes a change.

## 10. Choosing the best static K (profile workload only)

For K=1 and K=3: score(K) = the mean, over the 9 profile open-loop pairs (3 rates × 3 seeds), of (median TPOT of K ÷ median TPOT of off), each pair taken at the same rate and seed. The lower score wins. If the two scores are within 5% of each other (the higher one is less than 1.05 times the lower one), choose K=1. The choice is frozen before Session B.

## 11. Goodput (reported, not judged)

- `--goodput ttft:1000 tpot:50`. A request is good if its TTFT is at most 1,000 ms and its TPOT is at most 50 ms.
- Reported per run: goodput (good requests per second) and the share of completed requests that were good.
- These are research thresholds chosen for this project, not production targets.
- vLLM gives a request with 1 or fewer output tokens a TPOT of 0, so it always passes the TPOT target. Such requests are counted and reported, and not removed.
- Goodput at TTFT ≤ 500 ms may be computed afterwards from the saved per-request data, labelled exploratory.

## 12. What every run records

- The exact command, the prompt file and its checksum, the seed, and the arm order.
- Submitted, completed and failed requests. Failed requests are never counted as good.
- Requests with 1 or fewer output tokens.
- The offered rate, and the achieved request rate and output throughput.
- Median and p90 of TPOT and TTFT, end-to-end latency, goodput and the good share.
- Speculative-decoding counters before and after the run (draft tokens per draft, acceptance).
- The running and waiting request gauges, sampled once a second, to show how many requests were really in flight and which K tier Dynamic SD was mostly in.
- Server logs and `nvidia-smi` snapshots, as in the gate.

All raw files are kept with checksums, as in `evidence/session1/` and `evidence/gate-v2/`.

## 13. Rough budget

This is not measured. It assumes a capacity of about 6 requests/s.

- **Session A:** setup about 10 minutes, capacity run about 1 minute, table sweep about 30 minutes (14 runs, 2 server starts), and 36 open-loop runs about 90 minutes (12 server starts). About 2.2 hours.
- **Session B:** about 1.7 hours, plus any escalation runs.
- At $0.59 per hour list price, about $2.30 for both. The RunPod console shows the real bill.

**Budget cap: $5.00** (`hard_cap_usd: 5` in `configs/experiment.yaml`). This covers Sessions A and B together, including any escalation runs. It does not include session 1 or the V2 gate. No script enforces it in dollars. `scripts/lib.sh` only refuses new work after 3 hours of a session. So the RunPod console is checked before and during each session, and the pod is terminated by hand. If the console shows the cap would be passed, the work stops and we decide what to do. It does not just carry on.

## 14. Checks before any GPU run

The harness has CPU tests that must pass before Session A:

- The prompt-file script makes exactly 10 files (2 workloads × seeds 0 to 4), and their checksums match the recorded ones.
- Each file has exactly the 240 prompts of its workload, each once, with none missing and none from the other workload.
- For each seed, the benchmark command for all four arms uses the same prompt file and the same `--seed`, and includes `--disable-shuffle`.
- The same seed gives the same arrival times, and different seeds give different ones (using the benchmark's own schedule code).
- Open-loop commands have `--request-rate` and `--burstiness 1.0`, and no `--max-concurrency`.
- The table builder gives the expected table for made-up sweep data, including the example in section 6, and stops on missing or failed sweep data.

## 15. What we will not claim

- That Dynamic SD is faster or slower in general. Results hold for this model, this speculator, this GPU, vLLM 0.33.0 with Model Runner V2, and these workloads and rates.
- That any result is statistically significant in the usual sense.
- That task type alone explains a difference between the workloads.
- Anything about K=0, other K values, bursty traffic, other models or newer vLLM versions. vLLM 0.34.0 removed Model Runner V1, and later versions may change how K is chosen (for example open PR #66647).

## 16. Known limitations, stated before the runs

- Three seeds give a first look at run-to-run noise, not a precise estimate of it.
- The table is built from one seed of closed-loop data.
- Arm order and rate order are not fully balanced.
- C comes from one closed-loop run per workload.
- Answers are capped at 256 tokens. About 41% of answers hit the cap in the V2 gate runs.

## Changes after this commit

**7 December 2026: best static K and failed requests (section 10).** This clarifies the frozen method. It is not a new experimental decision. If any profile run used to choose the best static K has a failed request, a missing result or no valid median TPOT, the selection stops. The evidence is kept and the cause is found. Missing measurements are never filled in, and K is never chosen from incomplete data. Any replacement run keeps the original evidence and records why it was rerun. This matches the table sweep (section 6). Held-out evaluation keeps its own rule (section 9): failed requests give NOT JUDGED — FAILED REQUESTS, and the failures are still reported.

**9 December 2026: Session A attempt 1 stopped by an infrastructure fault. Server keep-alive raised to 75 s. Session A to be redone from the start.** This corrects the setup. It does not change the research question, the arms, the workloads, the rates rule, the table rule, the best-K rule or the verdict rules.

- *What happened.* On 8 December, attempt 1 measured capacity, ran the 14 sweep runs, built a table and finished 14 of the 36 measured runs. Then two runs had failed requests: `profile_measured_off_s0_heavy` (2 of 240, `Connection reset by peer`) and `profile_measured_k1_s1_moderate` (1 of 240, `Server disconnected`). The runner stopped under the repeated-failure rule in section 9.
- *Cause, from the vLLM 0.33.0 source.* The benchmark client keeps idle connections open for 60 seconds (`vllm/benchmarks/serve.py`, `keepalive_timeout=60`). The API server closes idle connections after `VLLM_HTTP_TIMEOUT_KEEP_ALIVE` seconds, 5 by default (`vllm/envs.py`; used in `vllm/entrypoints/launchers/api_server/entry.py`). A request sent on a connection the server is just closing fails with one of those two errors. Open-loop traffic leaves connections idle between arrivals. Closed-loop runs keep them busy, and none of those ever failed.
- *Cause, reproduced with a stand-in server, not with vLLM.* With the same client settings and a busy stand-in server: 14 of 3,200 requests failed with the 5-second setting (10 `Server disconnected`, 4 `Connection reset by peer`), and 0 of 3,200 with 75 seconds. Scripts and numbers: `tools/keepalive_repro/`. This supports the cause. It does not prove that every failure on the A40 had it. The fix counts as confirmed only when a real session runs without connection failures.
- *Not a Dynamic SD effect.* The failures hit the no-speculation and K=1 arms, at heavy and at moderate load.
- *Fix.* Every server starts with `VLLM_HTTP_TIMEOUT_KEEP_ALIVE=75` (`scripts/lib.sh`), so the server keeps idle connections longer than the client does. It applies to every arm and to the capacity, sweep, measured and escalation runs alike. The benchmark client is not changed, and nothing retries a failed request.
- *Attempt 1's data.* Kept in `evidence/session-a-attempt1/` as diagnostic evidence, with checksums. It is not valid for choosing the table or the best static K, or for any headline result, and none of it is used. Session A is to be redone from the start on a fresh pod with the fix: new capacity run, new sweep, new table. When this entry was written, that rerun had not happened yet. Attempt 1's table (`[[1,45,3],[46,64,1]]`) and capacity (5.23 requests/s) are recorded there and nowhere else.
- *Earlier interruption.* A start on 7 December was lost with its pod after the capacity run (5.27 requests/s). Nothing from it was kept or used.
