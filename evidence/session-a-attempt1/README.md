# Session A, attempt 1: stopped, kept as diagnostic evidence only

**In short.** This was the first real attempt at Session A (the profile workload) on 8 December 2026. It stopped partway, by its own rule, after two runs had failed requests. The cause was a mismatch in HTTP keep-alive settings between the benchmark client and the vLLM server, not anything about Dynamic SD. **Nothing in this folder is used to build the Dynamic SD table, to pick the best static K, or for any headline result.** Session A is to be redone from the start with the fix (not done as of 9 December 2026). The full account is in `docs/experiment-design.md`, under "Changes after this commit", 9 December 2026.

## What ran

- One NVIDIA A40 on RunPod, vLLM 0.33.0, Model Runner V2, repo commit 82d4834 (the same software and model versions as the V2 gate; see `logs/env.txt`).
- Capacity: C = 5.23 requests/s, so the rates were 1.0, 2.6 and 4.4 requests/s (`decisions/capacity_profile.json`).
- The 14 sweep runs, and the table they gave: `[[1,45,3],[46,64,1]]` (`decisions/table.json`).
- 14 of the 36 measured runs: all 12 runs of seed 0, then K=1 seed 1 at light and moderate.

## Why it stopped

| Run | Failed requests | Error |
|---|---|---|
| `profile_measured_off_s0_heavy` | 2 of 240 | `ClientOSError: [Errno 104] Connection reset by peer` |
| `profile_measured_k1_s1_moderate` | 1 of 240 | `ServerDisconnectedError: Server disconnected` |

The runner stops a step after two runs with failed requests (design, section 9). So it did.

The failures came from the connection, not from the server's answer. They hit the no-speculation and K=1 arms, at heavy and at moderate load. In the vLLM 0.33.0 source, the benchmark client keeps idle connections for 60 seconds, but the server closes them after 5. A request sent on a connection the server is just closing fails with exactly these two errors. `tools/keepalive_repro/` reproduces it with a stand-in server (not vLLM): 14 failures in 3,200 requests with the 5-second setting, none in 3,200 with 75 seconds.

## What is not right about this attempt (read before using anything here)

- The three failed requests are infrastructure failures, not measurements of the arms.
- The table and capacity here come from servers with the 5-second keep-alive. Session A is to be rerun from scratch, so nothing here will be mixed with the rerun.
- Only seed 0 is complete. No verdict or best-K choice was made from these runs, and none should be.
- `logs/.ipynb_checkpoints/env-checkpoint.txt` is a copy Jupyter made when `env.txt` was opened in the browser. It is the same as `logs/env.txt` and is kept so the checksum list stays complete.
- An earlier start on 7 December was lost when the pod went away after its capacity run (C = 5.27 requests/s). Nothing from it was kept.

## How to check the files

From this folder:

```
shasum -a 256 -c SHA256SUMS
```

Every line should say OK. The archive downloaded from the pod was `session_A-partial_20261208T214111Z.tgz`, SHA-256 `367fdff2e26881b8ff25485c215efe2b2853ea3149500f44b4b8ac87480941cb`. It is not in the repo.
