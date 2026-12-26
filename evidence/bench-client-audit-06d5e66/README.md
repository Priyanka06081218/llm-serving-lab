# Benchmark client audit on vLLM main `06d5e66` (raw evidence)

**In short.** On 23 and 26 December 2026 we tested vLLM's benchmark request
functions (`vllm/benchmarks/lib/endpoint_request_func.py` at main commit
`06d5e66d4671a8bfe95ee7728cfe5bfd85f90a12`, file sha256 starting `7b40b47e29a8`)
against a fake server with scripted timing. The metric arithmetic was correct.
Streams framed in ways the SSE standard allows were not: CRLF framing made
requests report success with truncated output and a too-short latency. Both
problems are already addressed by open upstream PRs (#61534, #64143, #64703).
The finding is F-009 in `FINDINGS.md`; the code is `tools/bench_client_audit/`.

## What ran

- CPU only, in a cloud Linux workspace. Library versions are in `versions.txt`.
- vLLM was not installed. The harness loads the one file above, unchanged.
- Commands, from `tools/bench_client_audit/` with `ERF_PATH` set to that file:
  `python run_audit.py`, `python crlf_burst.py`, `python sse_starlette_repro.py`.

## Files

- `run_audit.txt` and `results_run1.json`: 7 cases × 2 endpoints (completions
  and chat), with the expected and measured values.
- `crlf_burst.txt`: one 10-token stream with standard and with CRLF framing,
  tokens 3–6 sent back to back.
- `sse_starlette_repro.txt`: the same stream from a real `sse-starlette` server
  with its default `\r\n` framing, three trials.

## Results

| Case | Completions | Chat |
|---|---|---|
| One token per event | PASS | PASS |
| Three tokens per event | PASS | PASS |
| Role chunk, `: ping` comments, usage-only event | PASS | PASS |
| `data:` without the space | request failed | request failed |
| CRLF line endings | token count lost (0 instead of 10) | same |
| `id:` line before `data:` | request failed | request failed |
| `event:` line before `data:` | request failed | request failed |

Passing cases were within about 7 ms of the script (client overhead).

With CRLF and events arriving back to back, the request is reported as
successful, but the stream stops being parsed the first time two events share
one read. Over the three `sse-starlette` trials that left 2 or 3 of 10 tokens,
an output-token count of 0 and a latency of 0.25 to 0.31 s instead of about
0.50 s. The exact cut-off depends on timing.

## Known limits

- One request at a time, two request functions (`openai`, `openai-chat`).
- Whether the open PRs fix these cases was judged by reading their diffs, not
  by running them: an automatic safety check blocked running code from those
  unmerged branches. By reading, #61534 converts `\r\n` and `\r` to `\n` before
  splitting, which would fix the CRLF case; #64703 marks a stream that ends
  without `[DONE]` as failed, which would turn the silent wrong result into a
  reported failure; #64143 parses `data:` without the space and `id:`/`event:`
  lines.
- `calculate_metrics` in `serve.py` was read, not run.
- Main moved to `0e94d32` on 25 December. In this file the only change is how
  `prompt_tokens` is checked, which does not touch SSE parsing.

## How to check the files

From this folder:

    sha256sum -c SHA256SUMS

Every line should say OK.
