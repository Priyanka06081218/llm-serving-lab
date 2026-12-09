# Keep-alive reproduction (stand-in server, CPU only)

**What this is.** A small test that reproduces the connection failures that stopped Session A attempt 1, without vLLM and without a GPU. It pairs a stand-in HTTP server with an `aiohttp` client set up exactly like the client in `vllm bench serve` 0.33.0. Background: `docs/experiment-design.md`, "Changes after this commit", 9 December 2026.

**The mismatch.** In vLLM 0.33.0 the benchmark client keeps idle connections open for 60 seconds (`vllm/benchmarks/serve.py`, `keepalive_timeout=60`). The API server closes idle connections after `VLLM_HTTP_TIMEOUT_KEEP_ALIVE` seconds, 5 by default. If the client sends a new request on a connection just as the server closes it, the request fails.

## The files

| File | What it does |
|---|---|
| `client.py` | Uses the same `aiohttp` connector settings as `vllm bench serve` 0.33.0. Sends bursts of 40 requests, then waits 4.95 to 5.05 seconds, so many connections sit idle for about the server's keep-alive time |
| `busy_server.py` | A minimal uvicorn server with a configurable keep-alive. A background task keeps its event loop busy in short blocking slices, the way a server streaming many tokens is busy |
| `server.py` | The same server without the busy loop |

## How to run

```
python -m venv env && env/bin/pip install aiohttp uvicorn
env/bin/python busy_server.py 18008 5 &      # port, keep-alive in seconds
env/bin/python client.py 18008 80 40 4.95 5.05   # port, bursts, burst size, shortest and longest wait
kill %1
```

## Results (9 December 2026, aiohttp 3.14.5, uvicorn 0.56.0, Python 3.13)

| Server | Keep-alive | Requests | Failed |
|---|---|---|---|
| `busy_server.py` | 5 s | 3,200 | **14** (10 `Server disconnected`, 4 `Connection reset by peer`) |
| `busy_server.py` | 75 s | 3,200 | **0** |
| `busy_server.py` | 5 s (first, shorter try) | 1,600 | 3 (`Server disconnected`) |
| `server.py` (idle loop) | 5 s | 2,000 + 500 | 0 |
| `server.py` (idle loop) | 75 s | 500 | 0 |

The failures appeared only when the server's event loop was busy. With an idle loop the server reads a new request on an old connection before its keep-alive timer fires.

## What this does and does not show

- It shows that these client settings, against a server with a 5-second keep-alive, produce the same two errors Session A hit, and that a keep-alive longer than the client's 60 seconds removes them here.
- It does not show that vLLM itself behaves the same, or that every failure on the A40 had this cause. The stand-in is not vLLM. The fix in `scripts/lib.sh` (`VLLM_HTTP_TIMEOUT_KEEP_ALIVE=75`) counts as confirmed only when a real session runs without connection failures.
- The failure rate depends on timing and load, so these counts will vary from run to run.
