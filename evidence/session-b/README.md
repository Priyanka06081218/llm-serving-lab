# Session B: the held-out workload (raw evidence)

**In short.** On 10 December 2026 we ran Session B on one NVIDIA A40: the capacity run and the 36 measured runs on the held-out workload (rag, math_reasoning, translation), whose task types were not used to build the Dynamic SD table or to pick the best static K. All 8,640 measured requests succeeded and no condition needed escalation. These are the **headline results** of the experiment.

Against no speculation, Dynamic SD cut the median time per output token (TPOT) by 46 to 48% at every load, but made the median time to first token (TTFT) 7 to 13% slower, which is past the 5% line fixed before the runs. So the pre-registered verdict is HURTS at all three loads. Against static K=3 there was no clear difference, and every draft used K=3, so these runs say nothing for or against the adaptive part of the policy.

The rules behind every number are in `docs/experiment-design.md`. The decisions Session B used were read unchanged from `evidence/session-a/decisions/` and checked against that folder's `SHA256SUMS` before any run.

## What ran

- One NVIDIA A40 (46,068 MiB) on RunPod, driver 595.112.07, vLLM 0.33.0, Model Runner V2, prefix caching off, token budget 2048, server keep-alive 75 s on all 13 servers. Repo commit 44798cd. Versions in `logs/env.txt`, `logs/pip-freeze.txt` and `logs/model-revisions.txt`.
- Frozen from Session A: table `[[1,45,3],[46,64,1]]` and best static K=3.
- Capacity: C = 6.344 requests/s, so the open-loop rates were 1.3, 3.2 and 5.4 requests/s (`decisions/capacity_heldout.json`).
- Measured: 4 arms x 3 rates x 3 seeds = 36 open-loop runs of 240 prompts. Every run completed 240 of 240 requests, with no failed request.
- Escalation: none needed (no straddling condition). `verdicts_heldout_3seed.json` and `verdicts_heldout_final.json` are therefore identical.

## Verdicts (held-out workload)

Differences are Dynamic SD minus the reference, divided by the reference, one per seed (0, 1, 2). Negative means Dynamic SD was faster. From `decisions/verdicts_heldout_final.json`.

| Load | Reference | Median TPOT | Median TTFT | Verdict |
|---|---|---|---|---|
| light | no speculation | −47.4%, −48.4%, −47.5% | +13.3%, +10.7%, +11.7% | HURTS |
| light | static K=3 | −0.3%, −0.6%, +0.2% | +0.1%, −0.5%, −1.7% | NO CLEAR DIFFERENCE |
| moderate | no speculation | −47.8%, −48.4%, −47.6% | +9.8%, +10.0%, +11.9% | HURTS |
| moderate | static K=3 | −0.9%, −0.2%, −0.9% | −2.6%, −2.0%, +0.6% | NO CLEAR DIFFERENCE |
| heavy | no speculation | −48.1%, −47.6%, −46.5% | +10.2%, +8.5%, +6.9% | HURTS |
| heavy | static K=3 | −0.7%, −0.0%, −0.2% | +3.7%, +0.5%, −2.8% | NO CLEAR DIFFERENCE |

**How to read "HURTS" here.** It comes only from the TTFT guard: all nine TTFT differences against no speculation are above +5% (smallest +6.9%). TPOT got much better at the same time. Both numbers belong next to the label whenever it is quoted.

**Why it matches static K=3.** In all 9 Dynamic SD runs, the result files show draft tokens equal to exactly 3 x drafts (`spec_decode_draft_tokens` / `spec_decode_num_drafts`). The table allows only K=3 and K=1, and a single K=1 draft would make the total less than 3 x drafts, so every draft used K=3. The load never reached 46 scheduled requests, where the table switches to K=1: the most requests the client had in flight was 41 (heavy load, seed 0, `max_concurrent_requests`), and the server's running-requests gauge, sampled during each run, peaked at 35 (`logs/watch_*.log`).

## Descriptive numbers (not part of any verdict)

Medians per run, seeds 0, 1, 2. Goodput share is the fraction of requests with TTFT ≤ 1000 ms and TPOT ≤ 50 ms. These are shown for context only; the verdicts above were fixed by the pre-registered rules and are not changed by them.

| Load | Arm | TTFT (ms) | TPOT (ms) | End-to-end (s) | Goodput share |
|---|---|---|---|---|---|
| light | no speculation | 105, 108, 105 | 31.6, 31.4, 31.5 | 4.6, 4.6, 5.0 | 100%, 100%, 100% |
| light | Dynamic SD | 119, 119, 118 | 16.6, 16.2, 16.5 | 2.5, 2.5, 2.4 | 100%, 100%, 100% |
| moderate | no speculation | 126, 130, 123 | 37.0, 37.3, 36.9 | 5.4, 5.4, 5.4 | 97%, 99%, 100% |
| moderate | Dynamic SD | 138, 143, 138 | 19.3, 19.2, 19.3 | 2.9, 2.9, 2.9 | 100%, 100%, 100% |
| heavy | no speculation | 192, 190, 177 | 46.2, 45.6, 45.5 | 6.7, 6.6, 6.7 | 68%, 85%, 78% |
| heavy | Dynamic SD | 211, 206, 190 | 24.0, 23.9, 24.3 | 3.6, 3.4, 3.8 | 98%, 99%, 100% |

In absolute terms the first token arrived 10 to 20 ms later with Dynamic SD, while the whole response finished in roughly half the time. Static K=1 and K=3 are in the same file (`runs` in `decisions/verdicts_heldout_final.json`).

## Known limits

- **The adaptive part was not exercised.** At these rates Dynamic SD never left K=3. Whether it helps when load crosses its switch point is not tested here.
- **Why TTFT is slower is not established.** A likely reason is the extra draft work in the steps that produce the first token. That is a hypothesis.
- **The 5% TTFT guard is a choice** made before the runs. A different guard would give a different label; the raw differences above are what a reader should weigh.
- **Three seeds,** one pod, one A40, one model and draft pair (Qwen3-8B with its EAGLE-3 speculator), output length 256.
- **Arm order and rate order** are not fully balanced (design, section 8).
- **Spend was not checked against the $5 cap.** The design set a $5 budget for Sessions A and B together, checked by hand. Before this session the RunPod balance was checked instead of the total spent, so whether the cap was kept is not recorded. It does not affect any measurement.

## How to check the files

From this folder:

```
shasum -a 256 -c SHA256SUMS
```

Every line should say OK. The archive downloaded from the pod was `session_B_20261210T020750Z.tgz`, SHA-256 `a882678f1de196ce2fa332305fd12cf59592950e4376b369106f57223a11e718`. It is not in the repo.
