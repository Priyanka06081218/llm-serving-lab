# Spec-decode output contracts on vLLM main `b0632a4` (raw evidence)

**In short.** On 15 December 2026 the checker in `tools/spec_contracts/` ran on one NVIDIA A40 against vLLM main at commit `b0632a4c08b7dd2018e7256c350c5fc8691fa624`, with three servers: no speculation (the control), static K=3, and Dynamic SD. It found **no new bug**. Every contract passed on the control. On both speculative servers, the only failures were the already reported issue #70291 (per-request speculative-decoding metrics are missing when a stop string ends the answer). The finding is F-008 in `FINDINGS.md`.

## What ran

- RunPod, one NVIDIA A40 (as deployed; the logs do not print the GPU name). vLLM `0.35.0rc1.dev886+gb0632a4c0`, CUDA 13.2, Python 3.12. Repo commit `4a8c772`.
- The vLLM wheel came from the project's nightly index for that commit. The index publishes no hash, so the script downloaded the wheel, hashed it (`sha256 651e986a…8d81`, full value in `wheel_provenance.json`) and installed it with that hash pinned (`vllm-requirement.txt`). `install_check.txt` shows the installed version, the module version, the wheel URL and the CUDA build all match.
- Model `Qwen/Qwen3-8B`, speculator `RedHatAI/Qwen3-8B-speculator.eagle3` (EAGLE-3, 3 draft tokens). Every server: `--max-model-len 4096 --gpu-memory-utilization 0.90 --max-num-seqs 64 --max-num-batched-tokens 2048 --no-enable-prefix-caching`, server keep-alive 75 s. The two speculative servers also had `--per-request-spec-decode-metrics detailed`. Dynamic SD used the table `[[1,8,3],[9,64,1]]`. The exact flags each server received are in the `non-default args` line of its `server_*.log`.
- Commands on the pod, from a fresh clone at `4a8c772`, inside a new `uv` venv:
  `VLLM_COMMIT=b0632a4c08b7dd2018e7256c350c5fc8691fa624 nohup bash tools/spec_contracts/gpu_run.sh > /workspace/gpu_run.log 2>&1 &`
- Times (UTC, from the file stamps and `gpu_run.log`): install done 16:28, control done 16:32, K=3 done 16:34, Dynamic SD done 16:36, archive packed 16:36. About 8 minutes of script time. The script's own cost estimate was $0.09; the RunPod bill was not checked against it.
- Exit status 0 (bash reported the job as `Done`), which for this script means every phase ran and there were no new failures.

## Results

From `report_*.txt` and `*/results.json`. Each row counts contract checks, not requests.

| Server | Checks | Passed | Failed (all #70291) | Not exercised | New failures |
|---|---|---|---|---|---|
| no speculation | 68 | 58 | 0 | 10 | 0 |
| static K=3 | 83 | 65 | 8 | 10 | 0 |
| Dynamic SD | 141 | 123 | 8 | 10 | 0 |

- **Failures.** The same 8 on both speculative servers: four stop-string cases (stop string cut or kept, streamed or not), each failing two checks because `metrics.speculative_decoding` is missing. The answer itself was right: the text, token IDs, finish reason and stop reason were identical to the control's.
- **Not exercised (10 per server).** Four `max_tokens` checks, because those answers ended on a stop token or EOS before reaching the cap (as their cases intend). Six `stop_string` checks on the `n=3` cases, whose answers contained no stop string. Not exercised means the check could not apply, not that it passed.
- **Dynamic SD switching.** At light load (one request at a time, peak 1 running) all 237 steps drafted 3 tokens. At heavy load (peak 16 running, 92% of samples at or above the switch point of 9) 1,873 of 1,874 steps drafted 1 token. This matches the table. It is not proof that every scheduling decision was right.

## Known limits

- One pod, one A40, one model and speculator pair, one vLLM commit. Each case ran once.
- The checker tests response rules (limits, stops, token counts, streaming format, per-request metrics). It does not test answer quality, latency or throughput.
- Greedy answers were not always identical across servers. The stop-token and stop-string cases matched token for token, but long answers split later (for example "animals": control against K=3 at token 35) and the `min_tokens` case split at token 4 (26 tokens on the control, 11 on both speculative servers, all within the rules). I read this as floating-point differences between batch shapes, not a bug. I did not test that, for example by comparing logprobs.
- `gpu_run.log` was downloaded separately from the archive. It is covered by `SHA256SUMS` here, not by the hash printed on the pod.

## How to check the files

From this folder:

    sha256sum -c SHA256SUMS

Every line should say OK. The archive packed on the pod was `contracts_20261215T163647Z.tgz`, SHA-256 `9951669d20270004183a9d3663d4c95e36035d89da98f857d889e33fa231af71` (printed on the pod; the copy downloaded on 15 December matched it). It is not in the repo. The files here are that archive unpacked, byte for byte, plus `gpu_run.log`.
