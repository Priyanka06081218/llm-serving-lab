"""Build the exact benchmark commands and the run order for the controlled runs.

This file only plans. It runs nothing. The session script (a later piece) takes these
plans, starts each server with scripts/lib.sh, and runs the commands in order.

Everything here follows docs/experiment-design.md:
  section 5  one prompt file per workload and seed, read with --disable-shuffle
  section 6  the closed-loop sweep that the Dynamic SD table is built from
  section 7  the capacity run and the open-loop rates (0.20, 0.50, 0.85 of capacity)
  section 8  one server per arm per seed, the arm order by seed, rates light to heavy
  section 9  escalation runs (held-out only, seeds 3 and 4)
  section 11 the goodput targets

Commands are lists of arguments, not shell strings, so JSON values like --extra-body
and --speculative-config never need shell quoting. shell_line() turns a list into a
readable line for the logs.

Try it:  python scripts/bench_plan.py profile 6.2 '[[1,22,3],[23,64,1]]'
"""
import json
import shlex
import sys
from dataclasses import asdict, dataclass, field
from decimal import ROUND_HALF_UP, Decimal

from make_prompt_files import file_name

MODEL = "Qwen/Qwen3-8B"
SPECULATOR = "RedHatAI/Qwen3-8B-speculator.eagle3"
PORT = 8000
OUTPUT_LEN = 256
WARMUPS = 8
PROMPTS = 240
GOODPUT = ["ttft:1000", "tpot:50"]
EXTRA_BODY = '{"chat_template_kwargs":{"enable_thinking":false}}'

ARMS = ["off", "k1", "k3", "dynamic"]
STATIC_K = {"k1": 1, "k3": 3}
TABLE_K = {1, 3}
MAX_BATCH = 64                               # --max-num-seqs
SEEDS = [0, 1, 2]
ESCALATION_SEEDS = [3, 4]
RATE_FRACTIONS = {"light": "0.20", "moderate": "0.50", "heavy": "0.85"}
SWEEP_CONCURRENCY = [1, 2, 4, 8, 16, 32, 64]
CAPACITY_CONCURRENCY = 64

DATA_DIR = "/workspace/data/workloads"
RESULTS_DIR = "/workspace/results/controlled"


class PlanError(Exception):
    """The input does not fit the design (for example a table with K=2)."""


# ---------------------------------------------------------------- small rules
def round_rate(value):
    """Nearest 0.1 request/s, halves up, at least 0.1 (section 7). Decimal, so 0.35 rounds to 0.4."""
    rate = Decimal(str(value)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)
    return max(rate, Decimal("0.1"))


def rates(capacity):
    """The three open-loop rates for a measured capacity C (requests per second)."""
    c = Decimal(str(capacity))
    if c <= 0:
        raise PlanError(f"capacity must be positive, not {capacity}")
    return {level: str(round_rate(c * Decimal(f))) for level, f in RATE_FRACTIONS.items()}


def sweep_prompts(concurrency):
    """Prompts per sweep level: min(240, max(32, 4 x concurrency)) (section 6)."""
    return min(PROMPTS, max(32, 4 * concurrency))


def arm_order(seed):
    """Section 8: the arm order shifts by one place for each seed."""
    shift = seed % len(ARMS)
    return ARMS[shift:] + ARMS[:shift]


def check_table(table):
    """A Dynamic SD table must be what the section 6 builder can produce:
    ranges [start, end, K] from 1 to 64 with no gap or overlap, and K only 1 or 3."""
    if not isinstance(table, list) or not table:
        raise PlanError("the table must be a non-empty list of [start, end, K]")
    expected_start = 1
    for entry in table:
        if not isinstance(entry, list) or len(entry) != 3 or not all(isinstance(x, int) for x in entry):
            raise PlanError(f"bad table entry {entry!r}")
        start, end, k = entry
        if start != expected_start or end < start:
            raise PlanError(f"range {entry} does not continue from {expected_start - 1}")
        if k not in TABLE_K:
            raise PlanError(f"K={k} is not allowed; only 1 and 3")
        expected_start = end + 1
    if expected_start - 1 != MAX_BATCH:
        raise PlanError(f"the table must end at {MAX_BATCH}, not {expected_start - 1}")


def spec_config(arm, table=None):
    """The --speculative-config JSON for an arm, or None for 'off'."""
    if arm == "off":
        return None
    config = {"model": SPECULATOR, "method": "eagle3"}
    if arm in STATIC_K:
        config["num_speculative_tokens"] = STATIC_K[arm]
    elif arm == "dynamic":
        if table is None:
            raise PlanError("the dynamic arm needs a table")
        check_table(table)
        config["num_speculative_tokens"] = max(k for _, _, k in table)
        config["num_speculative_tokens_per_batch_size"] = table
    else:
        raise PlanError(f"unknown arm {arm!r}")
    return json.dumps(config, separators=(",", ":"))


def server_args(arm, table=None):
    """Arguments for lib.sh start_server after the server name. Only speculation differs."""
    config = spec_config(arm, table)
    return [] if config is None else ["--speculative-config", config]


# ---------------------------------------------------------------- benchmark commands
def bench_args(*, prompt_file, seed, num_prompts, result_dir, result_name,
               rate=None, concurrency=None, model=MODEL, port=PORT):
    """One `vllm bench serve` command as a list.

    Open loop: give rate, not concurrency. --max-concurrency is left out on purpose,
    because with it the real arrival rate can fall below --request-rate.
    Closed loop (capacity run and sweep): give concurrency; the rate is inf.
    """
    if (rate is None) == (concurrency is None):
        raise PlanError("give exactly one of rate (open loop) or concurrency (closed loop)")
    args = ["vllm", "bench", "serve",
            "--backend", "openai-chat", "--endpoint", "/v1/chat/completions",
            "--model", model, "--port", str(port),
            "--dataset-name", "spec_bench", "--dataset-path", prompt_file, "--disable-shuffle",
            "--skip-chat-template", "--extra-body", EXTRA_BODY,
            "--temperature", "0", "--seed", str(seed),
            "--output-len", str(OUTPUT_LEN), "--spec-bench-output-len", str(OUTPUT_LEN),
            "--no-oversample", "--num-prompts", str(num_prompts),
            "--num-warmups", str(WARMUPS),
            "--percentile-metrics", "ttft,tpot,itl,e2el", "--metric-percentiles", "50,90,95,99",
            "--goodput", *GOODPUT,
            "--save-result", "--save-detailed",
            "--result-dir", result_dir, "--result-filename", f"{result_name}.json",
            "--disable-tqdm"]
    if rate is not None:
        args += ["--request-rate", str(rate), "--burstiness", "1.0"]
    else:
        args += ["--request-rate", "inf", "--max-concurrency", str(concurrency)]
    return args


def shell_line(args):
    """A copy-and-paste version of a command, for logs."""
    return shlex.join(args)


# ---------------------------------------------------------------- plans
@dataclass
class Run:
    """One benchmark run, with everything needed to find it again."""
    name: str            # also the result file name, without .json
    workload: str
    kind: str            # capacity, sweep, measured or escalation
    arm: str
    seed: int
    condition: str       # "light", "moderate", "heavy", or "c016" for closed loop
    prompt_file: str
    result_file: str
    args: list


@dataclass
class ServerBlock:
    """One fresh server and the runs made on it, in order."""
    server: str          # the name given to lib.sh start_server
    arm: str
    server_args: list
    runs: list = field(default_factory=list)


def _prompt_file(workload, seed, data_dir):
    return f"{data_dir}/{file_name(workload, seed)}"


def _closed_run(workload, kind, arm, concurrency, num_prompts, data_dir, results_dir):
    name = f"{workload}_{kind}_{arm}_c{concurrency:03d}_s0"
    prompt_file = _prompt_file(workload, 0, data_dir)
    out = f"{results_dir}/{workload}"
    return Run(name, workload, kind, arm, 0, f"c{concurrency:03d}", prompt_file, f"{out}/{name}.json",
               bench_args(prompt_file=prompt_file, seed=0, num_prompts=num_prompts, result_dir=out,
                          result_name=name, concurrency=concurrency))


def _open_run(workload, kind, arm, seed, level, rate, data_dir, results_dir):
    name = f"{workload}_{kind}_{arm}_s{seed}_{level}"
    prompt_file = _prompt_file(workload, seed, data_dir)
    out = f"{results_dir}/{workload}"
    return Run(name, workload, kind, arm, seed, level, prompt_file, f"{out}/{name}.json",
               bench_args(prompt_file=prompt_file, seed=seed, num_prompts=PROMPTS, result_dir=out,
                          result_name=name, rate=rate))


def _check_workload(workload):
    if workload not in ("profile", "heldout"):
        raise PlanError(f"unknown workload {workload!r}")


def capacity_plan(workload, data_dir=DATA_DIR, results_dir=RESULTS_DIR):
    """Section 7: one no-speculation, closed-loop run at concurrency 64 on the seed 0 file."""
    _check_workload(workload)
    block = ServerBlock(f"{workload}_capacity_off", "off", server_args("off"))
    block.runs.append(_closed_run(workload, "capacity", "off", CAPACITY_CONCURRENCY, PROMPTS,
                                  data_dir, results_dir))
    return [block]


def sweep_plan(data_dir=DATA_DIR, results_dir=RESULTS_DIR):
    """Section 6: K=1 then K=3, each on one server, at every sweep level. Profile workload only."""
    blocks = []
    for arm in ("k1", "k3"):
        block = ServerBlock(f"profile_sweep_{arm}", arm, server_args(arm))
        for c in SWEEP_CONCURRENCY:
            block.runs.append(_closed_run("profile", "sweep", arm, c, sweep_prompts(c), data_dir, results_dir))
        blocks.append(block)
    return blocks


def measured_plan(workload, capacity, table, seeds=SEEDS, data_dir=DATA_DIR, results_dir=RESULTS_DIR):
    """Section 8: for each seed, the four arms in that seed's order, each on a fresh server
    that runs light, then moderate, then heavy."""
    _check_workload(workload)
    levels = rates(capacity)
    blocks = []
    for seed in seeds:
        for arm in arm_order(seed):
            block = ServerBlock(f"{workload}_{arm}_s{seed}", arm, server_args(arm, table))
            for level, rate in levels.items():
                block.runs.append(_open_run(workload, "measured", arm, seed, level, rate, data_dir, results_dir))
            blocks.append(block)
    return blocks


def escalation_plan(level, references, capacity, table, data_dir=DATA_DIR, results_dir=RESULTS_DIR):
    """Section 9: seeds 3 and 4 for Dynamic SD and the escalated reference(s), at one rate,
    held-out only. If both references are escalated at the same rate, Dynamic SD's runs are
    made once and serve both comparisons. The arm order keeps the shift-by-seed rule of section 8."""
    if level not in RATE_FRACTIONS:
        raise PlanError(f"unknown level {level!r}")
    if not references or any(r not in ("off", "k1", "k3") for r in references):
        raise PlanError(f"references must be off, k1 or k3, not {references!r}")
    rate = rates(capacity)[level]
    wanted = {"dynamic", *references}
    blocks = []
    for seed in ESCALATION_SEEDS:
        for arm in [a for a in arm_order(seed) if a in wanted]:
            block = ServerBlock(f"heldout_esc_{arm}_s{seed}_{level}", arm, server_args(arm, table))
            block.runs.append(_open_run("heldout", "escalation", arm, seed, level, rate, data_dir, results_dir))
            blocks.append(block)
    return blocks


def as_dicts(blocks):
    """The plan as plain data, for saving next to the results."""
    return [asdict(b) for b in blocks]


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 3:
        print("Usage: python scripts/bench_plan.py WORKLOAD CAPACITY TABLE_JSON")
        return 1
    workload, capacity, table = argv[0], float(argv[1]), json.loads(argv[2])
    try:
        blocks = measured_plan(workload, capacity, table)
    except PlanError as error:
        print(f"Stopped: {error}")
        return 1
    print(f"Rates for C = {capacity}: {rates(capacity)}")
    for block in blocks:
        print(f"\nserver {block.server}: {shell_line(block.server_args) or '(no speculation)'}")
        for run in block.runs:
            print(f"  {run.name}: {shell_line(run.args)}")
    print(f"\n{len(blocks)} servers, {sum(len(b.runs) for b in blocks)} runs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
