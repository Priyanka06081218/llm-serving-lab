# Findings

Each entry says what I found, how I checked it, what I still need to check, which vLLM version it is true for, and when to look at it again.

## F-001: KV cache size per token (Qwen3-8B, BF16)

**Fact.** Qwen3-8B has 36 layers, 8 KV heads and a head size of 128 (from its `config.json`). In BF16, every cached token needs 2 (keys and values) × 36 × 8 × 128 × 2 bytes = 147,456 bytes.

**Hypothesis.** I stated this formula before the run: vLLM's reported cache size divided by its reported token count should come out near 147,456 bytes per token.

**Experiment.** vLLM 0.33.0, one NVIDIA A40 (RunPod Secure Cloud, EU-SE-1), V1 model runner (`VLLM_USE_V2_MODEL_RUNNER=0`), started with `vllm serve Qwen/Qwen3-8B --max-model-len 4096 --gpu-memory-utilization 0.90`.

**Result.** The startup log reported 22.96 GiB of KV cache and 167,216 tokens. That is about 147,433 bytes per token, within 0.02% of the formula. (The log rounds to two decimals, so this is as close as the log lets me check.)

With the EAGLE-3 speculator added at K=3, the log reported 20.89 GiB and 148,000 tokens, about 151,557 bytes per token. One extra layer would give 147,456 × 37/36 = 151,552. This fits, but I haven't opened the speculator's config, so "one extra layer" is a guess for now.

**Upstream state.** Measured on vLLM v0.33.0 (tagged 31 Oct 2026).

**Re-check.** After any vLLM upgrade, or if the KV cache layout or block allocation changes.

**What this means for my experiments.** The A40 can hold about 167,000 tokens of KV cache for Qwen3-8B (about 148,000 with the speculator), so memory is not the limit at the short requests I plan to use. It only becomes a limit near 4,096 tokens per request, where about 36 requests fit at once. The startup log, not the formula alone, will set the concurrency ceiling for every run.


**Update, 24 Nov 2026.** In the first validation session the server without speculation reported 169,568 tokens of KV cache. The K=3 server reported 149,104 and the Dynamic SD server 149,232. F-001 measured 167,216 and about 148,000. They are close but not the same. The new runs added `--max-num-seqs 64`, which may explain it, but I have not tested that. So I read the cache size from each server's startup log every time and do not reuse an old number. Evidence: `evidence/session1/logs/server_off.log`, `server_k3.log`, `server_dynamic.log`.

## F-002: Dynamic SD smoke test (vLLM 0.33.0, one A40)

**Fact.** In vLLM 0.33.0, Dynamic SD is set with a list of `[start, end, K]` ranges called `num_speculative_tokens_per_batch_size`, inside `--speculative-config`. The docs say the range is picked by "concurrency".

**Hypothesis.** I used a throwaway table, `[[1,16,3],[17,64,1]]`, with `--max-num-seqs 64`. I expected that at a concurrency of 4, K would always be 3, so the number of draft tokens divided by the number of draft rounds would be 3.0.

**Experiment.** Same A40 and same flags as F-001, plus the EAGLE-3 speculator (`RedHatAI/Qwen3-8B-speculator.eagle3`, 3 draft tokens), `--max-num-seqs 64` and the table above. Then `vllm bench serve` with the random dataset, 128 tokens in and 128 out, 40 requests, `--max-concurrency 4`, `--temperature 0`.

**Result.** The server took the table without a validation error. The benchmark reported 2,781 draft rounds and 8,343 draft tokens, which is exactly 3.00 per round, so K was 3 as the table says for 1 to 16 requests. The counts also add up: 2,342 accepted tokens plus one token per round (2,781) is 5,123, and the run generated 5,120.

One more thing I noticed: mean inter-token latency was 36.09 ms and mean time per output token was 19.76 ms, a ratio of 1.83. The acceptance length was 1.84. I think the match is because speculation delivers several tokens at once, but I haven't tested that explanation. The acceptance rate (28%) probably says little, because the random dataset is made-up text. I will measure acceptance on real text later.

**What the startup logs told me.**
- With Dynamic SD, vLLM printed: "Overriding cudagraph_mode from FULL_AND_PIECEWISE to PIECEWISE for reliability". I haven't checked which mode the static speculative server used.
- The static K=3 server printed that `max_num_scheduled_tokens` was set to 2048 "based on the speculative decoding settings". I haven't checked what the no-speculation server used.
- The no-speculation server printed that vLLM's default sampling settings were replaced by the model's own (`temperature` 0.6, `top_k` 20, `top_p` 0.95). The log suggests `--generation-config vllm` to stop that. I will set temperature 0 on every request.
- The Dynamic SD docs' examples all start with `VLLM_USE_V2_MODEL_RUNNER=0`, so all my servers did too. The speculator's model card says it was tested on vLLM 0.11.0. I ran 0.33.0 and it worked in this one test.

**Not checked yet.**
- A run at concurrency 32, where the table says K=1.
- What the other servers used for the CUDA graph mode and `max_num_scheduled_tokens`.
- Why `vllm bench serve` reported "Peak concurrent requests: 7" with `--max-concurrency 4`. I need to read its code before saying anything about it.

**Upstream state.** vLLM v0.33.0 (tagged 31 Oct 2026). Run on 4 Nov 2026.

**Re-check.** After a vLLM upgrade, and after the concurrency 32 run.

**Update, 24 Nov 2026.** Answers from the first validation session's logs (`evidence/session1/logs/`):

- CUDA graph mode: the baseline and the static K=3 servers both used `FULL_AND_PIECEWISE`. Only the Dynamic SD server was lowered to `PIECEWISE`. So the confound is real. Any difference between the dynamic arm and the other arms includes this setting.
- `max_num_scheduled_tokens`: the static K=3 and Dynamic SD servers both printed that it was set to 2048 because of the speculative settings. The baseline log has no such line. What the baseline used is still unknown.
- The concurrency 32 run is done. See F-003.
- "Peak concurrent requests" in the benchmark output: in v0.33.0 `serve.py`, line 753, the value is `int(np.max(concurrent_requests_per_second))`. I think this counts per-second bins, not requests alive at one moment, but I have not tested that. It read 13 at a limit of 8 and 42 at a limit of 32. I do not use it. I use the server gauge `vllm:num_requests_running`. In the saved gauge files the running count never went above the limit (maximum 4 at limit 4, 16 at 16, 32 at 32).

## F-003: How vLLM picks K for Dynamic SD (code reading)

**What I found.** Each time vLLM plans one step of work, it first decides which requests run in that step. Dynamic SD uses how many requests that is to look up K in my table. It counts requests, not tokens, so ten short requests and ten long ones both count as 10.

The count includes requests that are still reading their prompt, not only the ones already generating. The scheduler adds requests to the step's list in two places. One is the requests that are already running, and some of those are still working through a long prompt in pieces. The other is the requests taken from the waiting line, which are new ones and ones that were paused and are now resuming. The K lookup happens after both.

**How I checked.** I only read the code. It is in vLLM v0.33.0, file `vllm/v1/core/sched/scheduler.py`, inside the function `schedule()`. The two places are at lines 1001 and 1569, and the K lookup is at lines 1709 to 1714. I did not run anything on a GPU for this one.

**Not checked yet.**
- Whether a request that is still reading its prompt gets draft tokens in that step. If it doesn't, my table's count includes requests that K doesn't really apply to.
- What the code does between lines 1569 and 1709. I only know the lookup comes after the two places because of the line numbers.
- Whether the table picks the right K at concurrency 32. That needs a GPU run. Answered on 24 Nov 2026: the server does use K=1 at concurrency 32 (see the result below). Whether K=1 is a good choice there is still open.

**Upstream state.** This is true for vLLM v0.33.0.

**Re-check.** If I change the vLLM version, read these lines again first, because the scheduler changes often and this may no longer be true.

**Prediction (written before the run; result below).** If K really depends on the number of requests in a step, then with my table (K=3 for 1 to 16 requests, K=1 for 17 to 64), a run with 32 requests in flight should show about 1 draft token per draft. I get that number from the `/metrics` page by dividing total draft tokens by total drafts. It won't be exactly 1.00, because at the start and end of the run fewer than 17 requests are in a step, and those steps use K=3. I'll call the prediction confirmed if the ratio is below 1.5, and wrong if it is near 3.00 like the concurrency-4 run. Anything in between means I have to find out why before I conclude anything. I'm writing the threshold down now, before the run, so I can't move it afterwards. The run needs a fresh server so counters from earlier runs aren't mixed in.

The question about requests that are still reading their prompt needs its own test, which I haven't designed yet.

**Result (run on 24 Nov 2026, fresh Dynamic SD server).** Same table `[[1,16,3],[17,64,1]]`, `--max-num-seqs 64`, 160 prompts at concurrency 32, 8 warmup requests.

- Concurrency 32: 16,362 draft rounds and 17,194 draft tokens, which is **1.05 draft tokens per draft**. My written limit was 1.5, so the prediction is **confirmed**.
- Control at concurrency 4 (48 prompts): 3,669 rounds and 11,007 draft tokens, exactly 3.00, as in F-002.
- If every round used K=1 or K=3, then about 416 of the 16,362 rounds (2.5%) used K=3. I think those are steps at the start and end of the run with fewer than 17 requests, but I did not check that.
- These counts include the warmup requests. The benchmark tool's own counters, which I think leave the warmups out, give 16,250 rounds and 16,858 draft tokens, which is 1.04.

Acceptance per draft token went from 0.42 at K=3 to 0.64 at K=1. That is averaging, not better drafts. The benchmark tool also saves acceptance by draft position. Position 1 was accepted 0.656 of the time in the static run at concurrency 8, 0.658 in the dynamic run at concurrency 4 and 0.663 in the dynamic run at concurrency 32. Positions 2 and 3 were about 0.41 and 0.21 in the K=3 runs. With K=1 only the best position is counted.

What this confirms: the table is looked up by the number of requests in a step, and above 16 the server really uses K=1. What it does not answer: whether requests still reading their prompt count in that number (still open), and whether K=1 at concurrency 32 is a good choice. That needs static K=1 and K=3 runs at the same load.

Evidence: `evidence/session1/logs/validate.log` (lines 790 to 795), `snap_dyn_*.json`, `results/validate/dyn_c32.json` and `dyn_c04.json`.

## F-004: Spec-Bench prompt lengths (measured with the Qwen3 tokenizer)

**What I found.** All 480 prompts fit comfortably in the 4,096-token limit. The longest is 1,500 tokens (a summarization prompt), well under the 3,840 I can allow once I leave 256 tokens for the answer. The counts include the chat template with thinking off, which is what the server will build.

The prompts fall into two groups. Most categories are short: qa has a median of 23 tokens, translation 51, math_reasoning 66, and the eight 10-question categories have medians between 31 and 219. Summarization (median 672, longest 1,500) and rag (median 735, longest 855) are much longer. That is the biggest difference between the workloads this dataset offers.

Estimate: even 64 requests of the longest size (1,500 prompt tokens plus 256 output tokens) need about 112,000 tokens of KV cache. F-001 measured about 148,000 with the speculator loaded, so memory should not be the limit. The server's startup log will confirm this.

**What this means for my experiments.** Any split into a profile workload and a held-out workload will mostly be a split between short-prompt and long-prompt traffic. If I put summarization and rag on one side, the two workloads differ in how much prompt each request carries, and not only in what kind of text it is. I will keep that in mind when I read any difference between the profile and held-out results.

**How I checked.** I ran `scripts/check_prompt_lengths.py` on my Mac with Transformers 4.57.1. The tokenizer repo revision was b968826d9c46dd6066d109eabc6255188de91218, and the dataset file matched SHA-256 4b6d33e79484f9841c487ee87d1cf6aa8c6066f61d5d482ff09e5a007fafdf04. The full output is in `docs/prompt-lengths.txt`.

**Not checked yet.**
- How long the answers are. Prompt lengths say nothing about output lengths. The qa questions may get very short answers, which would give speculation little to work with. I will measure output lengths in the validation session, using only the server without speculation.
- Which categories go into which workload. That is not decided.

**Upstream state.** This is about the dataset, not vLLM. The data is pinned by the hash above, and Spec-Bench's main branch can change.

**Re-check.** If the dataset file, the tokenizer revision or the context limit changes.

## F-005: First validation session (vLLM 0.33.0, one A40)

**What this was.** A validation run, not the experiment. I wanted to know that my scripts work, what the server does without speculation, and which settings could confuse a later comparison. Every number below comes from the raw files in `evidence/session1/` (checksums in `SHA256SUMS`, the commands in `logs/commands.log`). Each configuration was run once.

**Setup.** One NVIDIA A40 (46,068 MiB), driver 595.112.07, CUDA 13.2. vLLM 0.33.0, torch 2.14.0+cu132, transformers 5.20.2, Python 3.12.3, repo commit `c314ef5`. Models: `Qwen/Qwen3-8B` and the EAGLE-3 speculator `RedHatAI/Qwen3-8B-speculator.eagle3` (exact revisions in `logs/model-revisions.txt`). Every server used `--max-model-len 4096 --gpu-memory-utilization 0.90 --max-num-seqs 64` and `VLLM_USE_V2_MODEL_RUNNER=0`. Every benchmark used `vllm bench serve` with the Spec-Bench dataset, temperature 0, seed 0, 256 output tokens, 8 warmup requests, the chat template applied once and thinking off.

**Check 1: the prompt path.** `logs/validate.log` (lines 25 to 28) shows 24 tokens when the chat template is applied once and 36 if it were applied twice. The server path gave the once-applied result. Across the 1,496 generated texts in the result files, none contains a `<think>` or `</think>` tag.

**Check 2: output lengths** (concurrency 16, Spec-Bench categories):

| Category | Prompts | Median output tokens | Reached the 256 cap |
|---|---|---|---|
| humanities | 10 | 256 | 100% |
| stem | 10 | 256 | 100% |
| coding | 10 | 256 | 90% |
| math | 10 | 256 | 70% |
| math_reasoning | 80 | 239 | 42% |
| qa | 80 | 204 | 42% |
| reasoning | 10 | 230 | 50% |
| roleplay | 10 | 208 | 50% |
| rag | 80 | 195 | 36% |
| summarization | 80 | 197 | 19% |
| writing | 10 | 194 | 30% |
| extraction | 10 | 69 | 10% |
| translation | 80 | 24 | 0% (longest 70) |

Translation barely generates anything, and extraction is short. Humanities, stem, coding and math almost always run to the cap. The eight MT-bench categories have only 10 prompts each, so I make no claim about any single one. My summary script prints the lower of the two middle values for an even count, so its "len50" column reads 55 for extraction, where the true median is 69. I used the true median here. The script needs fixing.

**Check 3: baseline capacity** (no speculation, one run per level; the number of prompts grows with the level):

| Concurrency | Prompts | Output tok/s | Median first token (ms) | Median time per token (ms) | p99 time per token (ms) |
|---|---|---|---|---|---|
| 1 | 24 | 34 | 64 | 29.1 | 29.4 |
| 2 | 32 | 64 | 89 | 29.4 | 29.6 |
| 4 | 48 | 131 | 92 | 29.7 | 30.5 |
| 8 | 64 | 238 | 97 | 30.7 | 31.3 |
| 16 | 96 | 425 | 106 | 32.6 | 34.7 |
| 32 | 160 | 748 | 128 | 37.4 | 41.6 |
| 64 | 256 | 1,101 | 230 | 47.1 | 70.0 |

Throughput grows about 32 times from concurrency 1 to 64, and the time per token grows only about 1.6 times. So decoding on this GPU is far from saturated at these loads, which is where speculation has room to help. Concurrency 64 equals `--max-num-seqs`.

**Check 4: static K=3 against the baseline at concurrency 8** (64 prompts). Throughput 382 against 238 tok/s. Median time per token 18.6 against 30.7 ms. Acceptance 0.43 per draft token, 2.28 tokens per round, by position 0.656, 0.408 and 0.215. The first-token times (139 against 97 ms) are not comparable, because of the prefix cache (below).

**Check 5: text agreement.** At temperature 0 I compared the generated texts of runs on the same prompts:

| Comparison | Identical texts |
|---|---|
| Static K=3 at c=8 against baseline at c=8 | 30 of 64 (47%) |
| Baseline at c=8 against baseline at c=16 (control, no speculation) | 32 of 64 (50%) |
| Dynamic SD at c=4 against baseline at c=4 | 26 of 48 (54%) |
| Dynamic SD at c=32 against baseline at c=32 | 65 of 160 (41%) |

Two baseline runs with different batch sizes already disagree on half the prompts, so most of the disagreement is not about speculation. This does not show that speculation leaves the output unchanged either. It only shows this test cannot tell the two apart.

**A lead, not a result: Dynamic SD against the baseline.** Single runs, same prompts:

| | Baseline c=4 | Dynamic c=4 | Baseline c=32 | Dynamic c=32 |
|---|---|---|---|---|
| Output tok/s | 131 | 237 | 748 | 800 |
| Median time per token (ms) | 29.7 | 16.4 | 37.4 | 34.4 |
| p99 time per token (ms) | 30.5 | 21.2 | 41.6 | 68.1 |
| Median first token (ms) | 92 | 110 | 128 | 236 |
| p99 first token (ms) | 155 | 115 | 232 | 1,337 |

At concurrency 4 the dynamic server is clearly faster in this run. At concurrency 32 the average is a little better and the tail is worse. I do not claim that Dynamic SD hurts the tail, because these things differ between the arms:

- Prefix caching was on for all three servers (`enable_prefix_caching=True` in each log). The dynamic server was fresh, while the baseline sweep ran later on a server that had already seen many of the same prompts. I think this inflates the dynamic first-token times, but I did not measure it. A hit rate of about 52% was read from the live metrics page during the session, but that reading was not saved in the evidence files.
- CUDA graph mode: `PIECEWISE` for the dynamic server, `FULL_AND_PIECEWISE` for the others.
- `max_num_scheduled_tokens` was 2048 on the two speculative servers. The baseline's value is unknown. In the dynamic run at concurrency 32 the server's waiting queue reached 14 requests (`logs/running_dyn_c32.csv`). The baseline sweep has no gauge file, so I cannot say whether the baseline queued less.
- Each result is one run, and I have no repeat to tell me how large normal noise is. The only hint is the baseline at concurrency 16: 425 tok/s with 96 prompts and 436 with 64 prompts.
- There is no static K=3 or K=1 run at concurrency 32, so I cannot say whether the table `[[1,16,3],[17,64,1]]` is a good rule.

**Not checked yet.**
- Run-to-run noise. Every configuration needs repeats.
- What prefix caching does to the comparison. `--disable-prefix-caching` exists in the 0.33.0 help text. I have not yet started a server with it.
- The baseline's `max_num_scheduled_tokens` and its startup config.
- Whether the per-position acceptance changes with the kind of text. I only looked at the Spec-Bench mix.
- The F-004 prompt counts used transformers 4.57.1. The pod had 5.20.2. I did not repeat the counts on the pod.
- `scripts/setup.sh` does not install the benchmark extra. I installed `vllm[bench]==0.33.0` by hand on the pod. The script is not fixed yet.

**Upstream state.** vLLM v0.33.0 (tagged 31 Oct 2026). Run on 23 and 24 Nov 2026.

**Re-check.** After any vLLM upgrade, and before the experiment design is frozen.

**What this means for my experiments.** These are decisions I still have to make and log, not decisions already made:
- Whether to turn prefix caching off for every arm, so a fresh and a warm server behave the same.
- Whether to add a baseline arm in `PIECEWISE` mode, so the CUDA graph mode is separated from Dynamic SD itself.
- How many repeats each configuration gets, so I know the noise before I read any difference.
- Which categories go into the profile and the held-out workload. Translation and extraction make very little output, so they say little about speculation.

## Upstream State — November 25, 2026

This entry records what changed in vLLM after my experiments were set up. It does not change F-001 to F-005, or any setting or result in this repo.

**My experiments.** The smoke test and session 1 ran vLLM 0.33.0 with Model Runner V1. `scripts/lib.sh` starts every server with `VLLM_USE_V2_MODEL_RUNNER=0`. The experiments stay on 0.33.0.

**vLLM 0.34.0 removes Model Runner V1.** Its release page (16 Nov) says "Model Runner V1 is gone", and that `VLLM_USE_V2_MODEL_RUNNER=0` now fails at startup. So my scripts would not start a server on 0.34.0, and any upstream work has to target Model Runner V2 on current vLLM. The K lookup for Dynamic SD is in the scheduler, not in the model runner, so the code I read for F-003 is not tied to V1 or V2.

**PR #66647 changes what K is looked up by.** In 0.33.0 the scheduler looks up K by the number of requests scheduled in the step, `len(num_scheduled_tokens)` (F-003). The PR changes that one line to the number of running requests, `len(self.running)`. It adds one test, `test_scheduler_keys_dsd_tier_on_running_batch_during_ramp`. That test uses pipeline parallelism with 2 stages, so 5 requests are running but only 1 is scheduled in the step. With the table `[(1,4,3),(5,8,0)]` the old rule gives K=3 and the new rule gives K=0.

I read the code at the PR's merge preview, commit 6b11bfd (25 Nov 2026). The PR looked open: its branch was updated on 13 Nov, and GitHub still builds a merge preview for it. I could not read its review comments, so I don't know what the maintainers think of it.

**CPU test run.** I ran `tests/v1/spec_decode/test_dynamic_sd.py` at that commit on a Linux machine with no GPU.
- With the PR's rule: 18 passed, 1 failed. The failing test, `test_dynamic_sd_with_data_parallel[moe]`, needs the `ibm-research/PowerMoE-3b` config from Hugging Face, which that machine could not reach.
- With the old rule put back: the new test failed with `assert 3 == 0`, and the other 17 still passed. So the new test does catch the old behaviour.

This was not a clean vLLM install, so it is not a clean upstream test run:
- vLLM ran from its source folder, not built for CPU. I added a fake installed version ending in `+cpu`, so that vLLM would choose its CPU path.
- The config.json for `facebook/opt-125m`, which the tests read, was written by hand, because Hugging Face was blocked.
- PyTorch 2.14.0 came from PyPI (a CUDA build, used without a GPU). triton-cpu 3.8.0 was added, as vLLM's `requirements/cpu.txt` lists it.

I did not run the tests on my Mac.

**What this means for F-003.** F-003 and its 1.05 result describe the 0.33.0 rule: K by the scheduled count. If #66647 is merged, newer vLLM picks K by the running count, so the same table can give a different K.

On one GPU without pipeline parallelism, I think the two counts are usually the same, because running requests are scheduled first in each step. They split when the step's token budget (2048 in my static and dynamic servers, F-002) runs out before every running request gets a turn. I have not tested this. The 2.5% of rounds with K=3 at concurrency 32 (F-003 result) fits it, but does not show it.

This PR does not answer the open F-003 question about whether a request still reading its prompt gets draft tokens.

**Noted for later, not a finding.** The existing test `test_scheduler_uses_dsd_k_based_on_number_of_scheduled_requests` passes under both rules, because in it every running request is scheduled. After the PR its name no longer matches the rule.

**Upstream state.** vLLM 0.34.0 and PR #66647, as seen on 25 Nov 2026.

**Re-check.** Before any upgrade from 0.33.0, and when #66647 is merged or closed.

## Setup changes after session 1 (26 Nov 2026)

This entry records changes to the experiment setup that I made after session 1. It does not change F-001 to F-005. The session 1 numbers stay as preliminary findings, because they were measured with the old setup. The next results should be described as measurements with the new setup. They are not corrected versions of session 1.

**What changed**

| Setting | Session 1 | From now on |
|---|---|---|
| Prefix caching | On (the vLLM default) | Off for every arm |
| `max_num_batched_tokens` | Not set (2048 by default, by my reading of the code) | 2048, set explicitly for every arm |
| Model runner | V1 (`VLLM_USE_V2_MODEL_RUNNER=0`) | V2 (`=1`), checked on the A40 on 30 Nov 2026 (see below) |

vLLM 0.33.0, Qwen3-8B with the EAGLE-3 speculator, one A40, `--max-num-seqs 64` and `--max-model-len 4096` stay the same. So do the four arms and the research question.

**Why prefix caching is off.** In session 1 the nested prompt sets were repeated across runs, and I saw a hit rate of about 52% on the live page (not saved). I did not check where those hits came from. Turning it off means a fresh server and a warm one behave the same. This also changes one code path: with caching on, EAGLE uses extra lookahead block hashes (`vllm/config/vllm.py`, `num_hash_lookahead_tokens`). So the new runs are not the session 1 runs with the cache hits removed. Results must say they were measured with caching off.

**Why the token budget is explicit.** With a speculative config, vLLM sets `max_num_scheduled_tokens` equal to `max_num_batched_tokens` (`vllm/config/vllm.py`, `_set_max_num_scheduled_tokens`). Without one, the scheduler falls back to `max_num_batched_tokens` (`vllm/v1/core/sched/scheduler.py`, line 139). For this GPU the default is 2048, so I think all arms had the same budget in session 1, but the baseline log did not print it. Setting it explicitly removes the question. I will record the resolved values at startup.

**Why V2.** On V1, vLLM 0.33.0 changes Dynamic SD's CUDA graph mode from `FULL_AND_PIECEWISE` to `PIECEWISE` (`vllm/config/vllm.py`, `_maybe_override_dynamic_sd_cudagraph_mode`). The warning says "for reliability" and points to V2. The Dynamic SD docs say full graphs work only with Model Runner V2. The other arms kept full graphs in session 1, so the Dynamic SD arm differed in two ways: its K policy and its graph mode. On V2 the code captures one full decode graph for each K the table can give (`vllm/v1/worker/gpu/cudagraph_utils.py`). V1 is also removed in vLLM 0.34.0, so V1 results would be about a runner that no longer exists.

I used V1 in session 1 because the Dynamic SD docs' examples set `VLLM_USE_V2_MODEL_RUNNER=0` (F-002). It was not a requirement. By my reading of `use_v2_model_runner`, V2 is the default in 0.33.0 when Triton is installed and nothing in the config is unsupported, and EAGLE-3 is not on the unsupported list. That is code reading. I have not run it. The scripts set the value to 1 explicitly, so if V2 cannot run a server, it fails loudly and does not fall back to V1.

**What V2 has to show before I use it.** On the A40, with this exact model and speculator:
- All four arms start with V2.
- The resolved CUDA graph mode is recorded for every arm. V2 for every arm does not by itself guarantee the same mode, so I check it. If the modes differ, I work out a common supported setting before I compare any speed numbers.
- Static K=1, static K=3 and Dynamic SD all produce drafts.
- With the Dynamic SD table `[[1,16,3],[17,64,1]]`: draft tokens per draft is close to 3 at concurrency 4 and close to 1 at concurrency 32, as in F-003.
- No failed requests.
- The KV cache and GPU memory are still large enough.

**If V2 fails.** I use V1 with `PIECEWISE` on every arm, so only the K policy differs. Results from V1 with each arm's own default graph mode would be labelled as end-to-end configuration comparisons, not as measurements of the Dynamic SD policy. The scripts do not have this fallback yet. I will add it only if V2 fails.

**What the V2 check showed (30 Nov 2026).** I ran the check on one A40 with this exact model and speculator. All ten checks in `docs/v2-gate-checklist.md` passed. Raw files and checksums are in `evidence/gate-v2/`.
- All four arms started with V2. Prefix caching was off and the token budget was 2048 on every arm.
- The resolved CUDA graph mode was `FULL_AND_PIECEWISE` on all four arms, with both graph kinds captured and no override warning. So the Dynamic SD arm no longer differs from the others in graph mode.
- K=1, K=3 and Dynamic SD all produced drafts.
- Draft tokens per draft was 3.00 at concurrency 4 and 1.05 at concurrency 32, the same as F-003 on V1. These counters include the warmup requests.
- No failed requests. No out-of-memory errors. KV cache sizes: 169,504 tokens (no speculation), 149,072 (K=1), 147,248 (K=3), 154,352 (Dynamic SD).

**What the check does not show.** It says nothing about which arm is faster, and each arm was run once. The no-speculation arm still does not print its resolved scheduling budget. I did not check asynchronous scheduling. The Dynamic SD KV cache is 4.8% larger than the K=3 cache, although both allow at most 3 draft tokens. I don't know why. The fallback (V1 with `PIECEWISE` on every arm) was not needed and is still not implemented.

**Upstream state.** vLLM 0.33.0 (code read on 25 and 26 Nov 2026; V2 run on the A40 on 30 Nov 2026).

**Re-check.** After any vLLM upgrade, or any change to the server settings.

## F-006: Controlled benchmark — Dynamic SD against no speculation and static K (vLLM 0.33.0, one A40)

**What this was.** The experiment fixed in `docs/experiment-design.md` before the controlled runs. Session A (9 Dec 2026 UTC, profile workload) built the Dynamic SD table and picked the best static K. Session B (10 Dec 2026 UTC, held-out workload: rag, math_reasoning, translation) used those two decisions unchanged, on task types they were not chosen on. Session B gives the headline results; Session A is in-sample. Raw files and checksums: `evidence/session-a/` and `evidence/session-b/`.

**Setup.** One NVIDIA A40, vLLM 0.33.0, Model Runner V2, `Qwen/Qwen3-8B` with `RedHatAI/Qwen3-8B-speculator.eagle3`, prefix caching off, token budget 2048, `--max-num-seqs 64`, server keep-alive 75 s (F-007). Four arms: no speculation, static K=1, static K=3, and Dynamic SD with the table `[[1,45,3],[46,64,1]]`. Open-loop Poisson arrivals at 20%, 50% and 85% of the measured no-speculation throughput (closed loop, 64 concurrent requests), measured separately for each workload. Three seeds, 240 prompts per run, a fresh server per arm and seed. Session A picked static K=3 as the reference.

**Result (Session B, held-out).** All 36 runs completed 240 of 240 requests: 8,640 requests, none failed. No condition needed escalation.

| Load | Against | Median TPOT | Median TTFT | Verdict |
|---|---|---|---|---|
| light | no speculation | −47.4, −48.4, −47.5% | +13.3, +10.7, +11.7% | HURTS |
| moderate | no speculation | −47.8, −48.4, −47.6% | +9.8, +10.0, +11.9% | HURTS |
| heavy | no speculation | −48.1, −47.6, −46.5% | +10.2, +8.5, +6.9% | HURTS |
| all three | static K=3 | within ±1% | within ±4% | NO CLEAR DIFFERENCE |

**How to read it.** Dynamic SD cut the median time per output token by 46 to 48%, but the median time to first token went up by 7 to 13%. Every seed was past the +5% TTFT line fixed before the runs, so the verdict against no speculation is HURTS. The label is misleading without both numbers next to it.

In absolute terms, at light load the first token arrived at about 119 ms instead of 105 to 108 ms, while the whole response took about 2.5 s instead of 4.6 to 5.0 s. At heavy load, 98 to 100% of requests met TTFT ≤ 1 s and TPOT ≤ 50 ms with Dynamic SD, against 68 to 85% without speculation. These are descriptive and change no verdict.

**Dynamic SD behaved as static K=3.** In all nine Dynamic SD runs of each session, the draft counters gave draft tokens = exactly 3 x drafts. The table allows only K=1 and K=3, so every draft used K=3. The table switches to K=1 at 46 scheduled requests. The most requests the client had in flight was 38 in Session A and 41 in Session B, and the server's sampled running-request gauge was lower still. Those peaks explain why it never switched; the counters are what show which K was used.

The K=1 tier was never used. So this experiment gives no evidence for or against adapting K.

**Session A agrees (in-sample).** Same verdicts at all three loads: against no speculation, TPOT −44.4 to −45.8% and TTFT +6.2 to +14.0%, HURTS; against static K=3, NO CLEAR DIFFERENCE.

**Additional observation (exploratory).** At light load in Session B, the median TTFT was about 105 to 108 ms without speculation, 109 to 110 ms with static K=1 and 119 to 120 ms with static K=3. The first-token cost grows with K. That fits the idea that draft work slows the steps that produce the first token, but these runs do not show the cause, and I have not tested it.

**What this does not show.**
- Whether adapting K helps: the policy never picked K=1.
- Other GPUs, models, output lengths, or loads above 85% of the measured throughput.
- Why TTFT is slower.
- Whether a 5% TTFT line suits every application. A different line could give a different label; the measured differences are in the tables either way.
- Whether the $5 budget was kept. The RunPod balance was checked, not the total spent. This limits the cost claim, not any latency measurement.

**Upstream state.** In vLLM 0.33.0, Dynamic SD picks K by the number of requests scheduled in the step (F-003). At the last upstream check (25 Nov 2026), PR #66647 proposed using the number of running requests instead. Running requests can never exceed the client's in-flight count, which stayed at 41 or below, so I expect K=3 under that rule too. I have not run it. Upstream not re-checked since 25 Nov 2026.

**Re-check.** After a vLLM upgrade, a change to the server settings, or loads that reach the table's switch point.

## F-007: Connection failures from a keep-alive mismatch (vLLM 0.33.0 bench client and server)

**What happened.** Session A attempt 1 (8 Dec 2026) stopped by its own rule after two measured runs had failed requests: 2 of 240 in `profile_measured_off_s0_heavy` (`Connection reset by peer`) and 1 of 240 in `profile_measured_k1_s1_moderate` (`Server disconnected`). The failures were in the connection, not in the server's answers, and they hit the no-speculation and K=1 arms, so they were not caused by Dynamic SD. Evidence: `evidence/session-a-attempt1/`.

**Likely cause (source reading and reproduction).** In vLLM 0.33.0 the benchmark client keeps idle connections open for 60 seconds (`vllm/benchmarks/serve.py`, `keepalive_timeout=60`). The API server closes idle connections after `VLLM_HTTP_TIMEOUT_KEEP_ALIVE` seconds, 5 by default. Open-loop arrivals leave connections idle for random gaps between requests, so the client can reuse a connection just as the server closes it. The source settings identify the mismatch; the stand-in reproduction below shows that it produces these two errors.

**Reproduction without vLLM.** `tools/keepalive_repro/` pairs a stand-in uvicorn server with an `aiohttp` client set up like the vLLM 0.33.0 bench client, on a CPU:

| Server | Keep-alive | Requests | Failed |
|---|---|---|---|
| busy event loop | 5 s | 3,200 | 14 (10 `Server disconnected`, 4 `Connection reset by peer`) |
| busy event loop | 75 s | 3,200 | 0 |
| idle event loop | 5 s | 2,500 | 0 |

The failures appeared only when the server's event loop was busy, as a vLLM server is while streaming tokens.

**The fix.** Every server now starts with `VLLM_HTTP_TIMEOUT_KEEP_ALIVE=75`, longer than the client's 60 seconds (`scripts/lib.sh`, commit 33b86a0). Only the server keep-alive changed. The benchmark client, model, workloads, traffic settings and decision rules stayed the same, and no automatic retries were added: a failed request still counts as failed. Attempt 1 is kept as diagnostic evidence only; nothing from it was used for a decision or a result.

**On the real servers.** After the fix, Session A and Session B ran 88 benchmark runs on 28 servers, all with keep-alive 75: 18,880 requests, none failed. That includes the 72 measured runs (17,280 requests); the rest are the capacity and sweep runs. Evidence: `evidence/session-a/`, `evidence/session-b/`.

**What this does not show.**
- That keep-alive was the only possible cause on the A40. The before and after runs were on different pods and days, so this is not a controlled test on vLLM itself. The controlled test is the stand-in reproduction, which is not vLLM.
- How often this affects other users. It depends on load, timing and the arrival pattern.
- Whether 75 s is the best value. It is just longer than the client's 60 s.

**Upstream state.** vLLM 0.33.0 source. I have not checked whether newer vLLM has changed either default. That check comes before any upstream issue or PR.

**Re-check.** After a vLLM upgrade, or if the benchmark client or server keep-alive settings change.

## F-008: Spec-decode output contracts on vLLM main (commit b0632a4, one A40)

**Question.** With EAGLE-3 speculation on, static or Dynamic SD, does current vLLM still follow its own response rules: `max_tokens`, stop tokens, stop strings, `min_tokens`, rejected invalid requests, `n>1`, the streaming format, token counts and per-request speculative-decoding metrics?

**Setup.** The checker in `tools/spec_contracts/` (repo commit 4a8c772) on one A40, 15 Dec 2026. vLLM nightly wheel for commit `b0632a4c08b7dd2018e7256c350c5fc8691fa624` (`0.35.0rc1.dev886+gb0632a4c0`), hash-pinned because the index publishes none. `Qwen/Qwen3-8B` with `RedHatAI/Qwen3-8B-speculator.eagle3`, prefix caching off, token budget 2048, `--max-num-seqs 64`, server keep-alive 75 s. Three servers in turn: no speculation (control), static K=3, Dynamic SD with `[[1,8,3],[9,64,1]]`. The stop token and stop string were taken from the model's own control answers, so the cases do not depend on the model following an instruction. Evidence: `evidence/spec-contracts-b0632a4/`.

**Result.** No new bug.

| Server | Checks | Passed | Failed | Not exercised |
|---|---|---|---|---|
| no speculation | 68 | 58 | 0 | 10 |
| static K=3 | 83 | 65 | 8 | 10 |
| Dynamic SD | 141 | 123 | 8 | 10 |

- The control passed everything, which shows the cases and the derived stop token and stop string are sound.
- All 16 failures are the known issue #70291: per-request speculative-decoding metrics are missing when a stop string ends the answer. It happened for the stop string cut and kept, streamed and not, on both speculative servers. The answers themselves were correct and identical to the control's. #70291 reports the same thing with n-gram speculation on `/v1/completions`. This run adds EAGLE-3 on `/v1/chat/completions` on a newer main. It is not a new finding.
- Not exercised: four `max_tokens` checks (those answers stopped before the cap, as intended) and six `stop_string` checks on the `n=3` cases (no stop string in the answers). These checks could not apply, so they are not counted as passes.
- Dynamic SD drafted 3 tokens in all 237 steps at light load (peak 1 running) and 1 token in 1,873 of 1,874 steps at heavy load (peak 16 running, 92% of samples at or above 9). That matches the table. It does not prove every scheduling decision was right.

**What this does not show.**
- That these rules hold for other models, speculators, GPUs, commits or loads. One run of each case.
- Anything about answer quality, latency or throughput.
- That greedy output is the same with and without speculation. The stop cases matched token for token, but longer answers split later (token 35 at the earliest without `min_tokens`), and the `min_tokens` case split at token 4. I think this is floating-point drift between batch shapes, not a bug. Not tested.

**Upstream state (22 Dec 2026).** #70291 is open. Its fix, PR #70292, is approved by a maintainer and its CI passes, but it is not merged.

**Re-check.** After #70292 merges: the same checker on the merged commit should show the 16 failures gone. That run would confirm the fix for EAGLE-3 on chat completions. It is not needed for anything else.

## F-009: Benchmark metric arithmetic passes; SSE framing exposes known stream-integrity defects (vLLM main 06d5e66, CPU)

**Question.** Does `vllm bench serve` report correct TTFT, ITL, TPOT, latency and token counts when we know the true values?

**Setup.** `tools/bench_client_audit/` loads `vllm/benchmarks/lib/endpoint_request_func.py` from vLLM main `06d5e66d4671a8bfe95ee7728cfe5bfd85f90a12`, unchanged, and points its completions and chat request functions at a fake server with scripted timing (first token at 200 ms, then 50 ms gaps). CPU only, one request at a time. Expected values were written down before the runs, from vLLM's documented definitions. Evidence: `evidence/bench-client-audit-06d5e66/`.

**Result.**
- **Metric arithmetic: correct.** With one or three tokens per event, and with role chunks, `: ping` comments and usage-only events mixed in, every value was within about 7 ms of the script, and every count matched, on both endpoints.
- **SSE framing that the standard allows: not handled.** `data:` without the space, or an `id:` or `event:` line before `data:`, made the request fail.
- **CRLF framing gave wrong numbers silently.** With a real `sse-starlette` server (its default framing is `\r\n`), the request was reported as successful but parsing stopped the first time two events shared one network read: 2 or 3 of 10 tokens, an output-token count of 0, and a latency of 0.25 to 0.31 s instead of about 0.50 s, over three trials. `vllm bench serve` would then count the tokens by re-tokenizing the truncated text, so the server would look faster than it is. Xinference streams its OpenAI-compatible completions and chat endpoints through `sse-starlette` with the default framing.

**Not a new upstream finding.** All of this is already covered by open PRs:
- #61534 (CRLF framing in the same handler). By reading its diff, it converts `\r\n` and `\r` to `\n` before splitting, which would fix the CRLF case.
- #64143 (`data:` without the space, `id:`/`event:` lines).
- #64703 (a stream that ends without `[DONE]` counts as failed). By reading, that would turn the silent wrong result into a reported failure.

I did not run these PR branches: an automatic safety check blocked running code from unmerged branches, so the PR conclusions above are code reading only.

**What this does not show.**
- Anything about the `openai-responses`, audio or pooling request functions, or about many concurrent requests.
- That `calculate_metrics` in `serve.py` is correct beyond reading its code.
- How often real servers send CRLF. One widely used server does; others (llama-cpp-python, vLLM itself) send `\n`.

**Upstream state (26 Dec 2026).** #61534, #64143 and #64703 are open. Main moved to `0e94d32` on 25 Dec; in this file the only change is how `prompt_tokens` is checked, which does not touch SSE parsing.

**Re-check.** When any of those PRs merges: run `tools/bench_client_audit/` against the merged main. The CRLF case should then pass (#61534) or fail loudly (#64703 alone).
