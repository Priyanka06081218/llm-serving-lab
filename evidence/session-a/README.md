# Session A: the profile workload (raw evidence)

**In short.** On 9 December 2026 we ran Session A on one NVIDIA A40: the capacity run, the 14-run sweep that builds the Dynamic SD table, and the 36 measured runs on the profile workload. All 8,640 measured requests succeeded. This folder also holds the decisions Session B must use unchanged: the table and the best static K. The verdicts here are **in-sample** (the table was built on this same workload). The headline results come from Session B, on the held-out workload.

The rules behind every number are in `docs/experiment-design.md`. This is the rerun after attempt 1 (`evidence/session-a-attempt1/`), which was stopped by a keep-alive mismatch; see "Changes after this commit", 9 December 2026.

## What ran

- One NVIDIA A40 (46,068 MiB) on RunPod, driver 595.112.07, vLLM 0.33.0, Model Runner V2, prefix caching off, token budget 2048, server keep-alive 75 s on every server. Repo commit 33b86a0. Versions in `logs/env.txt`, `logs/pip-freeze.txt` and `logs/model-revisions.txt`.
- Capacity: C = 5.165 requests/s, so the open-loop rates were 1.0, 2.6 and 4.4 requests/s (`decisions/capacity_profile.json`).
- Sweep: K=1 and K=3 at concurrency 1 to 64. The table it gave is `[[1,45,3],[46,64,1]]` (`decisions/table.json`, with every level's TPOTs and ratios).
- Measured: 4 arms x 3 rates x 3 seeds = 36 open-loop runs of 240 prompts. Every run completed 240 of 240 requests, with no failed request.

## Decisions made from this session

| Decision | Result | File |
|---|---|---|
| Dynamic SD table | `[[1,45,3],[46,64,1]]`: K=3 up to 45 scheduled requests, K=1 above | `decisions/table.json` |
| Best static K | **K=3**. Mean median TPOT relative to no speculation: K=3 0.551, K=1 0.676 | `decisions/static_k.json` |

Session B reads these two files from this folder and checks them against `SHA256SUMS`. It never builds its own.

## In-sample verdicts (profile workload)

Differences are Dynamic SD minus the reference, divided by the reference, one per seed (0, 1, 2). Negative means Dynamic SD was faster.

| Load | Reference | Median TPOT | Median TTFT | Verdict |
|---|---|---|---|---|
| light | no speculation | −45.2%, −45.1%, −45.0% | +14.0%, +13.3%, +13.0% | HURTS |
| light | static K=3 | −0.8%, −0.9%, −0.8% | −1.3%, −2.9%, −1.1% | NO CLEAR DIFFERENCE |
| moderate | no speculation | −45.8%, −45.4%, −45.3% | +13.7%, +12.4%, +10.9% | HURTS |
| moderate | static K=3 | −0.3%, +0.7%, +0.3% | +0.7%, −3.0%, +1.4% | NO CLEAR DIFFERENCE |
| heavy | no speculation | −44.4%, −44.6%, −44.9% | +13.4%, +6.2%, +11.5% | HURTS |
| heavy | static K=3 | −0.4%, −0.1%, +0.2% | +3.9%, −2.1%, −1.9% | NO CLEAR DIFFERENCE |

**How to read "HURTS" here.** Against no speculation, Dynamic SD cut the time per output token by about 45% at every load, but made the first token 6 to 14% slower. The rule fixed before the runs counts a TTFT regression above 5% in all three seeds as harm, so the label is HURTS. Both numbers belong next to the label whenever it is quoted.

**Why it matches static K=3.** In all 9 Dynamic SD runs, the result files show exactly 3.00 draft tokens per draft (`spec_decode_draft_tokens` / `spec_decode_num_drafts`). The table only switches to K=1 at 46 scheduled requests, and the load never got there. The most requests the client ever had in flight was 38 (heavy load, seed 0, `max_concurrent_requests`). The server's running-requests gauge, sampled during each run, peaked at 34 (`logs/watch_*.log`). So every draft in these runs used K=3 (the table allows only K=3 and K=1, and a single K=1 draft would make the total less than 3 x drafts). Dynamic SD never used its K=1 tier. This was predicted before the measured runs, once the table was known.

## Known limits

- **In-sample.** The table and the best K were chosen on this workload.
- **The adaptive part was not exercised.** At these rates Dynamic SD never left K=3. Whether it helps when the load crosses its switch point is not tested here.
- **Why TTFT is slower is not established.** A likely reason is the extra draft work in the steps that produce the first token. That is a hypothesis.
- **Three seeds,** one pod, one A40. Heavy seed 1's TTFT difference (+6.2%) is close to the 5% line.
- **Arm order and rate order** are not fully balanced (design, section 8).

## How to check the files

From this folder:

```
shasum -a 256 -c SHA256SUMS
```

Every line should say OK. The archive downloaded from the pod was `session_A_20261209T232917Z.tgz`, SHA-256 `2b9aeeef79157c5d6313cc4c9e01c02275308a8610ea9ea5a5ce465b367b2524`. It is not in the repo.
