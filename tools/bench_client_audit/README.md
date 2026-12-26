# Benchmark client audit

Checks the numbers `vllm bench serve` reports by pointing vLLM's own request
functions at a fake server whose timing we script. Because we wrote the
script, we know the true answers in advance. The finding is F-009 in
`FINDINGS.md`; the evidence from the first run is in
`evidence/bench-client-audit-06d5e66/`.

## How it works

- `harness.py` loads `vllm/benchmarks/lib/endpoint_request_func.py` from a
  vLLM checkout, unchanged, and runs a fake OpenAI server. Each scenario says
  when every streamed event is sent, what it contains, and how it is written on
  the wire (`standard`, `no_space`, `crlf`, `with_id`, `with_event`).
- `run_audit.py` runs the scenarios against both the completions and the chat
  request functions and compares the results with values written down before
  the run, using vLLM's documented definitions:
  - TTFT: request start to the first event that carries a token
  - ITL: gaps between consecutive token events
  - latency: request start to the last token event (usage-only events excluded)
  - TPOT: (latency − TTFT) / (output tokens − 1)

  Timings may be off by up to 25 ms (client overhead). Counts must match exactly.
- `crlf_burst.py` repeats one stream with standard and CRLF framing, with
  tokens 3–6 sent back to back, so several events land in one network read.
- `sse_starlette_repro.py` does the same with a real `sse-starlette` server
  (`EventSourceResponse` with its defaults), which frames events with `\r\n`.

## Running it

CPU only. Python 3.12 or newer.

    python -m venv .venv && . .venv/bin/activate
    pip install "aiohttp>=3.14.4" regex tqdm numpy sse-starlette fastapi uvicorn
    export ERF_PATH=/path/to/vllm/vllm/benchmarks/lib/endpoint_request_func.py
    python run_audit.py
    python crlf_burst.py
    python sse_starlette_repro.py

The fake server prints tracebacks when the client gives up on a request
early; those are expected. Pipe stderr to `/dev/null` to hide them.

## Limits

- Only the `openai` (completions) and `openai-chat` request functions are
  covered, with one request at a time.
- `calculate_metrics` in `serve.py` is checked by reading its code, not run.
- Where a CRLF stream is cut off depends on when two events first share a
  network read, so the truncated length varies from run to run.
