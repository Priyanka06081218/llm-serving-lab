# Dynamic Speculative Decoding in vLLM: faster tokens, a later first token

*LLM Serving Lab, technical report. Priyanka Sadam, December 2026.*

**Summary.** I tested vLLM's Dynamic Speculative Decoding (Dynamic SD) against no speculation and against the best static draft length, on one NVIDIA A40 with Qwen3-8B and its EAGLE-3 speculator, under rules fixed before the runs. On a held-out workload, Dynamic SD cut the median time per output token by 46 to 48% but made the first token 7 to 13% slower, which the pre-registered rule counts as harm. It showed no clear difference from static K=3, and every draft it made used K=3: the load never reached the point where its table switches, so the adaptive part was not tested. Along the way, a keep-alive mismatch between vLLM's benchmark client and server broke the first attempt; I traced it, reproduced it on a CPU and fixed it.

## 1. The question

In speculative decoding, a small draft model proposes K tokens and the main model checks them in one forward pass. Every accepted token saves a decode step, so output arrives faster. But the draft work and the rejected tokens cost compute, and under load that compute competes with other requests in the batch. So the best K depends on load.

vLLM's Dynamic SD picks K at every step from a hand-written table, keyed by the number of requests scheduled in that step (code reading in F-003). The question was: compared with no speculation and with the best fixed K, when does it help, make no difference, or hurt, on prompts its table was not built on?

## 2. Method

The full design is in [`experiment-design.md`](experiment-design.md), committed before any measured run. In short:

- **Setup.** One A40 (48 GB), vLLM 0.33.0 with Model Runner V2, `Qwen/Qwen3-8B` and `RedHatAI/Qwen3-8B-speculator.eagle3`, at most 256 output tokens, temperature 0. Every arm had the same server settings: prefix caching off, a 2048-token step budget, at most 64 running requests, and server keep-alive 75 s (section 4). A check before the benchmark confirmed that all four arms ran Model Runner V2 with the same CUDA graph mode.
- **Arms.** No speculation, static K=1, static K=3, and Dynamic SD.
- **Two workloads from Spec-Bench, 240 prompts each.** Profile: summarization and qa plus eight small MT-bench categories. Held-out: rag, math_reasoning and translation, task types the table and K were not chosen on.
- **Session A (profile) made two decisions.** The table came from a closed-loop sweep of K=1 and K=3 at 1, 2, 4, 8, 16, 32 and 64 concurrent requests: K=3 at a level if its median TPOT was more than 5% below K=1's. K=3 won at 1 to 32 (TPOT ratios 0.82 to 0.88); at 64 the ratio was 0.97, so the rule picked K=1, and the boundary floor(√(32×64)) = 45 gave the table `[[1,45,3],[46,64,1]]`. The best static K was K=3 (mean TPOT ratio to no speculation 0.55, against 0.68 for K=1).
- **Session B (held-out) used both decisions unchanged.** It read them from the committed Session A evidence and checked them against their checksums before running.
- **Traffic.** Open-loop Poisson arrivals at 20%, 50% and 85% of the no-speculation throughput, measured closed-loop at 64 concurrent requests (held-out: 1.3, 3.2 and 5.4 requests/s). Three seeds, a fresh server for every arm and seed, and the arm order rotated by seed.
- **Verdict rule, fixed in advance.** Median TPOT is the main metric and median TTFT a guard. Dynamic SD HELPS if its TPOT is more than 5% better in all three seeds and its TTFT is no more than 5% worse in any. It HURTS if its TPOT, or its TTFT, is more than 5% worse in all three seeds. Otherwise: NO CLEAR DIFFERENCE. A run with failed requests is not judged; held-out results that straddle the line get two more seeds.

## 3. Results

![Median TPOT and TTFT by offered load for no speculation, static K=1, static K=3 and Dynamic SD, held-out workload](heldout_latency.png)

*Figure 1. Held-out workload (Session B). Points are medians across three seeds; bars show the lowest and highest seed.*

All 36 held-out runs completed 240 of 240 requests (8,640 in total, none failed), and no result needed extra seeds. Differences are Dynamic SD minus the reference, over the reference, for seeds 0, 1 and 2:

| Load | Against | Median TPOT | Median TTFT | Verdict |
|---|---|---|---|---|
| light | no speculation | −47.4, −48.4, −47.5% | +13.3, +10.7, +11.7% | HURTS |
| moderate | no speculation | −47.8, −48.4, −47.6% | +9.8, +10.0, +11.9% | HURTS |
| heavy | no speculation | −48.1, −47.6, −46.5% | +10.2, +8.5, +6.9% | HURTS |
| all three | static K=3 | within ±1% | within ±4% | NO CLEAR DIFFERENCE |

**The trade-off.** Against no speculation, tokens came almost twice as fast, but every seed's first token was more than 5% later, so the rule says HURTS. The label needs both numbers beside it. In absolute terms, at light load the first token took about 119 ms instead of 105 to 108 ms, and the whole response took about 2.5 s instead of 4.6 to 5.0 s. At heavy load, 98 to 100% of requests met TTFT ≤ 1 s and TPOT ≤ 50 ms with Dynamic SD, against 68 to 85% without speculation. These are descriptive and change no verdict. Whether 10 to 20 ms of extra first-token time matters depends on the application; that is why the guard was fixed before the runs rather than chosen after.

**Which K Dynamic SD used.** In all nine Dynamic SD runs, the server's draft counters gave draft tokens equal to exactly 3 × drafts. With only K=1 and K=3 in the table, a single K=1 draft would break that equality, so every draft used K=3. The client never had more than 41 requests in flight, below the switch at 46. Dynamic SD and static K=3 also had the same acceptance (about 45% of draft tokens, 2.36 tokens per step), consistent with both using K=3. That does not show the two have the same overhead.

**Session A agrees.** On the profile workload (in-sample) the verdicts were the same at every load: TPOT −44.4 to −45.8%, TTFT +6.2 to +14.0%.

**Two observations I have not explained.**
- The first-token cost grows with K. At light load the median TTFT was 105 to 108 ms without speculation, 109 to 110 ms with K=1 and 119 to 120 ms with K=3. This fits the idea that draft work slows the steps that produce first tokens, but I did not test that.
- Speculation worked better on the held-out prompts than on the profile prompts: K=3 acceptance was 45% against 40%, and the TPOT gain 46 to 48% against 44 to 46%. These workloads differ in many ways, so I make no claim about why.

## 4. The keep-alive failure

The first attempt at Session A stopped by its own rule after two runs had failed requests: `Connection reset by peer` (2 of 240) and `Server disconnected` (1 of 240), in the no-speculation and K=1 arms. These were connection errors, not bad answers, and they did not involve Dynamic SD.

Reading the vLLM 0.33.0 source showed a mismatch. The benchmark client keeps idle connections for 60 seconds; the API server closes them after 5 (`VLLM_HTTP_TIMEOUT_KEEP_ALIVE`). Open-loop traffic leaves connections idle for random gaps, so the client can reuse a connection just as the server closes it.

To test this without a GPU, I paired a stand-in uvicorn server with an `aiohttp` client set up like vLLM's ([`tools/keepalive_repro/`](../tools/keepalive_repro/)):

| Server event loop | Keep-alive | Requests | Failed |
|---|---|---|---|
| busy | 5 s | 3,200 | 14 (10 disconnected, 4 reset) |
| busy | 75 s | 3,200 | 0 |
| idle | 5 s | 2,500 | 0 |

In the stand-in tests, failures appeared with a busy event loop, like a server streaming tokens, but not with an idle one. The fix changed one thing: every server starts with a 75 s keep-alive, longer than the client's 60 s. The client, model, workloads, traffic and rules stayed the same, and no retries were added. After the fix, both sessions ran 88 benchmark runs on 28 servers, 18,880 requests, with none failed.

This is strong but not complete evidence. The source shows the mismatch and the stand-in shows that it can produce these errors, but on vLLM itself it is a before-and-after comparison on different pods and days, not a controlled test.

## 5. What this does and does not show

- **The adaptive part was not tested.** The policy never switched K, so this is evidence about Dynamic SD as configured here, not about adapting K. There are two reasons, both visible in the data. The table's switch point came from closed-loop concurrency (64 in flight), while open-loop traffic at 85% of throughput kept fewer requests in flight (at most 41). And at 64 the sweep had K=3 still about 3% faster than K=1; K=1 was chosen only because that lead was under the 5% margin. So on this setup, switching to K=1 may not have gained much anyway. That last point rests on one sweep run per level.
- **The cause of the TTFT cost is not established.**
- **The label depends on the 5% guard.** Another line could give another label; the measured differences in section 3 do not change.
- **Scope.** One GPU type, one model and speculator pair, output capped at 256 tokens, loads up to 85% of the measured throughput, three seeds.
- **Cost.** The $5 budget was checked against the account balance, not the total spent, so I cannot say it was kept. This does not affect any measurement.

## 6. What I would do next

1. **Exercise both table branches on purpose.** Use loads that reach the switch point, for example rates at and above the measured throughput, or measured runs at a fixed 48 to 64 concurrent requests, and fix the comparison rules before the runs, as here.
2. **Find where the first-token time goes.** Time the steps that produce first tokens with and without drafting, at one load and one seed, before drawing any conclusion.
3. **Check the keep-alive mismatch upstream.** See whether current vLLM still has the 60 s and 5 s defaults and whether an issue or fix exists. Only then open an issue or PR.
4. **Re-check the K lookup.** PR #66647 proposed keying K on running rather than scheduled requests. Here the in-flight count stayed below 46 either way, so I expect the same K, but newer vLLM should be re-checked.

## Reproducing and checking

- Rules: [`docs/experiment-design.md`](experiment-design.md). Findings: [`FINDINGS.md`](../FINDINGS.md), F-006 (results) and F-007 (keep-alive).
- Raw evidence with checksums: [`evidence/session-a/`](../evidence/session-a/) and [`evidence/session-b/`](../evidence/session-b/), each with a README. CI checks every evidence folder against its checksums on every push.
- Keep-alive reproduction: [`tools/keepalive_repro/`](../tools/keepalive_repro/).
- The chart: `python scripts/make_chart.py`, from the committed Session B evidence. To rerun a session on a GPU: [the README](../README.md), "Running a GPU session".
