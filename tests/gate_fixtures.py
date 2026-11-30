"""Made-up V2 gate evidence for the tests. Nothing here is real vLLM output.

The lines copy the shape of the session 1 server logs (evidence/session1/logs) and the
V2 lines the 0.33.0 source can print. Real V2 logs may differ. That is what the
A40 gate is for.
"""
import json
import os

SPEC = "RedHatAI/Qwen3-8B-speculator.eagle3"
ARMS = ("off", "k1", "k3", "dynamic")
SPEC_TOKENS = {"k1": 1, "k3": 3, "dynamic": 3}
KV_TOKENS = {"off": "169,568", "k1": "149,200", "k3": "149,104", "dynamic": "149,232"}
RUNS = {"off": [("c08", 8, 64)], "k1": [("c08", 8, 64)], "k3": [("c08", 8, 64)],
        "dynamic": [("c04", 4, 48), ("c32", 32, 160)]}


def server_log(arm, v2=True, prefix=False, budget=2048, scheduled=2048, mode="FULL_AND_PIECEWISE",
               captures=("PIECEWISE", "FULL"), override=False, kv=None, oom=False, config=True):
    """The parts of a vLLM server log that the gate reads."""
    spec = ""
    nondefault = ("{'model_tag': 'Qwen/Qwen3-8B', 'model': 'Qwen/Qwen3-8B', 'max_model_len': 4096, "
                  f"'max_num_seqs': 64, 'max_num_batched_tokens': {budget}, 'enable_prefix_caching': {prefix}")
    if arm != "off":
        spec = f", speculative_config=SpeculativeConfig(method='eagle3', model='{SPEC}', num_spec_tokens={SPEC_TOKENS[arm]})"
        nondefault += ", 'speculative_config': {...}"
    nondefault += "}"
    lines = [f"(APIServer pid=1) INFO 11-26 10:00:00 [utils.py:1] non-default args: {nondefault}"]
    if override:
        lines.append("(APIServer pid=1) WARNING 11-26 10:00:01 [vllm.py:1079] Dynamic speculative decoding changes the "
                     "target verification length at runtime. Overriding cudagraph_mode from FULL_AND_PIECEWISE to "
                     "PIECEWISE for reliability.")
    if config:
        lines.append(
            "(EngineCore pid=2) INFO 11-26 10:00:05 [core.py:139] Initializing a V1 LLM engine (v0.33.0) with config: "
            f"model='Qwen/Qwen3-8B'{spec}, max_seq_len=4096, enable_prefix_caching={prefix}, enable_chunked_prefill=True, "
            "compilation_config={'mode': <CompilationMode.VLLM_COMPILE: 3>, "
            f"'cudagraph_mode': <CUDAGraphMode.{mode}: (2, 1)>}}")
    if v2:
        lines.append("(EngineCore pid=2) INFO 11-26 10:00:06 [gpu_worker.py:513] Using V2 Model Runner")
    if arm != "off" and scheduled is not None:
        lines.append(f"(APIServer pid=1) WARNING 11-26 10:00:07 [vllm.py:2361] max_num_scheduled_tokens is set to {scheduled} "
                     "based on the speculative decoding settings. This may lead to suboptimal performance.")
    lines.append(f"(EngineCore pid=2) INFO 11-26 10:00:30 [kv_cache_utils.py:1147] GPU KV cache size: {kv or KV_TOKENS[arm]} tokens, "
                 "Maximum concurrency for 4,096 tokens per request: 36.40x")
    for name in captures:
        lines.append(f"Capturing CUDA graphs ({name}): 100%|##########| 19/19 [00:01<00:00, 13.49it/s]")
    lines.append("(EngineCore pid=2) INFO 11-26 10:00:40 [model_runner.py:1164] Graph capturing finished in 8 secs, took 0.40 GiB")
    if oom:
        lines.append("torch.OutOfMemoryError: CUDA out of memory.")
    return "\n".join(lines) + "\n"


def counters(arm, conc):
    """Draft counters one run adds. Dynamic SD uses K=3 up to 16 requests and K=1 above."""
    if arm == "off":
        return None
    per_draft = {"k1": 1.0, "k3": 3.0}.get(arm)
    if per_draft is None:
        per_draft = 3.0 if conc <= 16 else 1.05
    return {"drafts": 1000.0, "draft_tokens": 1000.0 * per_draft, "accepted_tokens": 600.0}


def result_json(n, texts=None, output_lens=None, errors=None, input_lens=None):
    texts = texts or [f"answer {i}" for i in range(n)]
    return {"num_prompts": n, "completed": n, "errors": errors if errors is not None else [""] * n,
            "input_lens": input_lens or [50 + i for i in range(n)],
            "output_lens": output_lens or [100 + (i % 3) for i in range(n)],
            "generated_texts": texts}


def command_line(name, conc, n, extra=""):
    """What lib.sh's log_cmd writes for one benchmark run."""
    return (f"[2026-11-26T10:05:00Z] vllm bench serve --backend openai-chat --model Qwen/Qwen3-8B --port 8000 "
            f"--dataset-name spec_bench --seed 0 --num-prompts {n} --max-concurrency {conc} "
            "--extra-body \\{\\\"chat_template_kwargs\\\":\\{\\\"enable_thinking\\\":false\\}\\} "
            f"--result-dir /workspace/results/v2gate --result-filename {name}.json {extra}\n")


def make_evidence(root, log_opts=None, skip_arms=(), results=None, ratios=None, command_extra=None,
                  metrics_queries=None):
    """Write a complete, passing set of gate evidence under root. Return (logs, results) paths.

    log_opts: arm -> keyword arguments for server_log. results: (arm, tag) -> result dict.
    ratios: (arm, tag) -> draft tokens per draft. command_extra: arm -> extra text in the c08 command.
    metrics_queries: arm -> value of vllm:prefix_cache_queries_total on the saved page.
    """
    logs, res = os.path.join(root, "logs"), os.path.join(root, "results")
    os.makedirs(logs)
    os.makedirs(res)
    log_opts, results, ratios = log_opts or {}, results or {}, ratios or {}
    command_extra, metrics_queries = command_extra or {}, metrics_queries or {}
    commands = []
    for arm in ARMS:
        if arm in skip_arms:
            continue
        with open(os.path.join(logs, f"server_gate_{arm}.log"), "w") as f:
            f.write(server_log(arm, **log_opts.get(arm, {})))
        with open(os.path.join(logs, f"gate_nvidia_{arm}_up.txt"), "w") as f:
            f.write("fake nvidia-smi\n")
        with open(os.path.join(logs, f"gate_metrics_{arm}.txt"), "w") as f:
            f.write(f"vllm:prefix_cache_queries_total{{engine=\"0\"}} {metrics_queries.get(arm, 0.0)}\n")
        for tag, conc, n in RUNS[arm]:
            name = f"gate_{arm}_{tag}"
            with open(os.path.join(res, f"{name}.json"), "w") as f:
                json.dump(results.get((arm, tag), result_json(n)), f)
            c = counters(arm, conc)
            if c is not None:
                ratio = ratios.get((arm, tag))
                after = dict(c)
                if ratio is not None:
                    after["draft_tokens"] = after["drafts"] * ratio
                for when, snap in (("before", {k: 0.0 for k in c}), ("after", after)):
                    with open(os.path.join(logs, f"snap_{name}_{when}.json"), "w") as f:
                        json.dump(snap, f)
            commands.append(command_line(name, conc, n, command_extra.get(arm, "") if tag == "c08" else ""))
    with open(os.path.join(logs, "commands.log"), "w") as f:
        f.writelines(commands)
    with open(os.path.join(logs, "gate_dataset.sha256"), "w") as f:
        f.write("4b6d33e79484f9841c487ee87d1cf6aa8c6066f61d5d482ff09e5a007fafdf04  question.jsonl\n")
    return logs, res
