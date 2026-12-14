# Speculative-decoding output contracts

**What this is.** A checker for promises vLLM makes about every response, which speculative decoding could break because it accepts several tokens per step: `max_tokens` is never exceeded, a stop token or stop string ends generation exactly where it should, `min_tokens` is honoured, `usage` matches the tokens returned, the event stream is well formed, and the per-request speculation metrics add up. It is a discovery tool for current vLLM `main`, not part of the benchmark in `scripts/`.

Each check gives one of three outcomes:

| Outcome | Meaning |
|---|---|
| PASSED | the condition happened and vLLM behaved as its code says it should |
| FAILED | the condition happened and the contract was broken |
| NOT_EXERCISED | the condition never happened, so the run says nothing about it |

A check never reports PASSED for something it did not see. Whether a stop condition happened is read from `finish_reason`, `stop_reason` and `token_ids`, never from the prompt and never from the text alone (vLLM removes stop strings from the text).

## How the stop conditions are chosen

Each server first gets baseline requests: greedy, no stop conditions. The stop conditions for the real checks are then taken from what the model actually generated, so nothing depends on the model obeying an instruction:

- **stop token:** a token id whose first appearance is at position 15 or later
- **stop string:** a whole word whose first appearance starts after character 60
- **min_tokens:** a short prompt that ended by itself after L tokens, asked again with `min_tokens` L+8
- **EOS ids:** the last token of any baseline answer that ended with `stop` and no `stop_reason`

If no candidate is found, that contract is reported NOT_EXERCISED.

## The rules, and where they come from

All from vLLM commit `b0632a4` (12 Dec 2026), read before this tool was written:

| Rule | Source |
|---|---|
| A stop token or EOS is the last token id, with nothing after it; it wins over `max_tokens` on the same token | `vllm/v1/core/sched/utils.py` (`check_stop`), `scheduler.py` (`_update_request_with_output` trims the step) |
| A stop string is cut from the text, or kept at its very end with `include_stop_str_in_output`; tokens after the one completing it are dropped | `vllm/v1/engine/detokenizer.py` |
| `min_tokens` masks stop tokens per position until the minimum exists | `vllm/v1/worker/gpu/sample/logit_bias.py` |
| `min_tokens > max_tokens` is rejected | `vllm/sampling_params.py` |
| Greedy sampling needs `n = 1` | `vllm/sampling_params.py` |
| Non-streaming `usage.completion_tokens` is `len(token_ids)` | `vllm/entrypoints/openai/chat_completion/serving.py` |
| Per-request speculation metrics: `n = 1` only, under `metrics.speculative_decoding`, with per-step arrays at `detailed` | `vllm/config/observability.py`, `vllm/entrypoints/generate/base/protocol.py` |

## Dynamic SD: was each tier really used?

`--k-tiers 3,1,9` sends 3 requests one at a time, then 16 at once, and samples `vllm:num_requests_running` from `/metrics` during each phase. The table switches on the requests *scheduled* in a step, which the run cannot see, so the two phases give different strength of evidence:

- **Light load is bounded by the client.** `run.py` sends the light requests one at a time and the checker must be the server's only client, so no step can schedule more than 1 request, and the table must give K=3. Mostly shorter drafts there is a real contradiction: **FAILED**. The sampled `/metrics` peak is only supporting evidence (a 0.1 s sample can miss a spike); if it shows more requests than the client sent, another client was using the server and the result is **NOT_EXERCISED**.
- **Heavy load is not a lower bound.** Many requests running does not prove many were scheduled in a given step. If K=1 is not the usual draft length there, the result is **NOT_EXERCISED**, reported as a lead that needs scheduler-level evidence, never FAILED.
- **PASSED** needs light load drafting mostly 3 and heavy load mostly 1, with the heavy phase reaching 9 running requests. It means both draft lengths were used as the table predicts, not that every scheduling decision was right.

The evidence line gives the peak running count and the share of samples at or above 9 for each phase.

## Stop strings and tokens

Stop strings are judged on the text and `stop_reason`, never by re-tokenising text. The tests include stop strings that span two tokens and end inside a third, streamed and not, cut and kept, and check that the token completing the stop string is the last one returned.

## Synthetic runs are labelled

`fake_server.py` marks every answer with a header. If any answer in a run carries it, the report starts with a SYNTHETIC banner and `results.json` has `"synthetic": true`: those failures were injected to test the checker, and none is a vLLM finding.

## Known upstream issues

A failure that matches one of these is reported under its number, never as a new finding:

- **#70291:** per-request speculation metrics are missing when a stop string ends generation (fix proposed in PR #70292).
- **#61661:** Prometheus generation-token stats count tokens trimmed past a stop string (open PR). The response checks here do not read those stats.

## Files

| File | What it does |
|---|---|
| `checks.py` | One function per contract, returning PASSED, FAILED or NOT_EXERCISED with a reason |
| `responses.py` | Turns a JSON or streamed response into one shape, recording stream protocol problems |
| `plan.py` | The baseline requests, how stop conditions are derived from them, and the contract requests |
| `run.py` | Sends everything to one server, keeps every raw request and response, and prints the report |
| `fake_server.py` | A CPU stand-in for vLLM's chat endpoint with switches that each break one rule. For tests only |
| `install_check.py` | Finds the exact wheel (with its hash) for the pinned commit and refuses any other install |
| `gpu_run.sh` | The whole pod run in order, with the stop rules and packing |

`tests/test_spec_contracts.py` runs the checker against the fake: a correct fake must give no failures, and each broken rule must make its matching check fail.

## GPU run plan (not run yet; needs approval of the cost first)

One A40 pod. From the repo folder:

```
pip install uv && uv venv /workspace/nightly --python 3.12 && source /workspace/nightly/bin/activate
VLLM_COMMIT=b0632a4c08b7dd2018e7256c350c5fc8691fa624 nohup bash tools/spec_contracts/gpu_run.sh > /workspace/gpu_run.log 2>&1 &
tail -f /workspace/gpu_run.log
```

`gpu_run.sh` does everything in order and enforces the stop rules:

1. **Install the pinned commit, or stop.** `install_check.py find-wheel` finds the one wheel for the commit and writes it as `vllm @ <url> --hash=sha256:<hash>` with the hash the index publishes; `uv` refuses a file that does not match. `install_check.py verify` then stops the run unless the installed version carries `+gb0632a4c0`, the package metadata records that commit's wheel URL, `vllm.__version__` agrees with the metadata, and PyTorch is built for CUDA 13.2 and sees the GPU. It never falls back to another commit.
2. **The control first:** a server without speculation, then the checker. If the control has any new failure, the run stops before the speculative servers, because a failure there means our rules (or vLLM's basics) are off.
3. **Static K=3, then Dynamic SD** with the table `[[1,8,3],[9,64,1]]` and the switch check `--k-tiers 3,1,9`. Every server gets `--per-request-spec-decode-metrics detailed` where speculation is on, and the lab settings: `--max-model-len 4096 --gpu-memory-utilization 0.90 --max-num-seqs 64 --max-num-batched-tokens 2048 --no-enable-prefix-caching`, server keep-alive 75 s. Between servers it waits until GPU memory is free.
4. **Pack** `/workspace/contracts` with a sha256, and print the download steps.

| Exit | Meaning |
|---|---|
| 0 | completed, no new failure |
| 1 | completed, K=3 or Dynamic SD had a new failure (a lead to check) |
| 3 | the pinned wheel could not be installed or verified; nothing ran |
| 4 | a server failed to start twice |
| 5 | the control had a new failure; speculative servers not run |
| 6 | a phase was due after the phase-start limit (80 minutes by default) |
| 7 | hard stop (85 minutes by default): the running step and the server were killed |

**Two time limits.** No phase starts after 80 minutes. At 85 minutes a watchdog stops whatever is running (install, server start or checker), packs what exists and exits with 7; the checker writes its raw evidence line by line, so a cut run keeps it. Every exit after the install packs what exists. **The script cannot terminate the pod** (that needs a RunPod API key): download the archive, check its sha256, and terminate the pod in the RunPod console. Expected time about 1 to 1.25 hours; set a phone timer for 1 hour 45 minutes as a backstop.

**Dry run without a GPU** (uses the fake server in place of `vllm serve`):

```
DRY_RUN=1 OUT=/tmp/contracts SERVE="python3 tools/spec_contracts/fake_server.py" bash tools/spec_contracts/gpu_run.sh
```

`VLLM_USE_V2_MODEL_RUNNER` is not set: at this commit vLLM no longer reads it, because Model Runner V2 is the only runner.

## What a clean run would and would not show

All contracts PASSED would mean these promises held on this commit, this model and drafter, and these requests. It would not show that they hold for every model, sampling setting, or load. A FAILED result is a lead, not a finding: it needs the smallest reproduction on the same commit and a search of open and merged PRs before anyone calls it new.
