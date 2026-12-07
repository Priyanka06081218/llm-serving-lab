"""Choose the Dynamic SD table and the best static K from the profile runs.

Two separate steps, both on the profile workload only (docs/experiment-design.md):

  build_table()      section 6: from the 14 closed-loop sweep runs (K=1 and K=3 at
                     concurrency 1 to 64), pick K at each level and turn the choices into
                     the [start, end, K] table that Dynamic SD uses.
  choose_static_k()  section 10: from the 27 profile open-loop runs of off, k1 and k3,
                     score K=1 and K=3 over the 9 (rate, seed) pairs and pick one.

Both stop instead of guessing. A missing file, a failed request, a run that stopped early,
a run made with other settings, or a missing median TPOT stops the step with a list of
every problem found. Nothing is filled in.

Both write a JSON record that keeps every number behind the choice (per-level TPOTs and
ratios, the 9 paired ratios, both scores) and the checksum of every result file used.
That record is committed before the held-out session.

Usage:
  python scripts/select_policy.py table RESULTS_DIR OUT.json
  python scripts/select_policy.py static-k RESULTS_DIR CAPACITY TABLE_JSON OUT.json
RESULTS_DIR is the folder that holds the profile/ result folder (the default is
/workspace/results/controlled).
"""
import hashlib
import json
import math
import sys

import bench_plan as bp

CHOOSE_K3_BELOW = 0.95     # section 6: K=3 only if its median TPOT is below 0.95 x K=1's
TIE_FACTOR = 1.05          # section 10: within 5%, choose K=1


class SelectionError(Exception):
    """The measurements are not complete or not valid. The message lists every problem."""


def _sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def _value(args, flag):
    return args[args.index(flag) + 1] if flag in args else None


def check_result(run):
    """Read one result file and check it against the run that was planned.

    Returns (result dict, list of problems). The result is only usable if the list is empty.
    """
    try:
        with open(run.result_file) as f:
            result = json.load(f)
    except FileNotFoundError:
        return None, [f"{run.name}: result file is missing"]
    except (OSError, ValueError) as error:
        return None, [f"{run.name}: result file cannot be read ({error})"]

    problems = []
    planned = int(_value(run.args, "--num-prompts"))
    if result.get("num_prompts") != planned:
        problems.append(f"{run.name}: {result.get('num_prompts')} prompts, planned {planned}")
    if result.get("completed") != planned:
        problems.append(f"{run.name}: {result.get('completed')} of {planned} requests completed")
    if result.get("failed", 0) != 0:
        problems.append(f"{run.name}: {result.get('failed')} failed requests")
    if any(e for e in result.get("errors") or []):
        problems.append(f"{run.name}: the result lists request errors")

    concurrency = _value(run.args, "--max-concurrency")
    if concurrency is not None and result.get("max_concurrency") != int(concurrency):
        problems.append(f"{run.name}: max concurrency {result.get('max_concurrency')}, planned {concurrency}")
    rate = _value(run.args, "--request-rate")
    if rate != "inf":
        if concurrency is None and result.get("max_concurrency") is not None:
            problems.append(f"{run.name}: has a client concurrency limit, planned none")
        if not _same_rate(result.get("request_rate"), rate):
            problems.append(f"{run.name}: request rate {result.get('request_rate')}, planned {rate}")

    tpot = result.get("median_tpot_ms")
    if not isinstance(tpot, (int, float)) or not math.isfinite(tpot) or tpot <= 0:
        problems.append(f"{run.name}: no valid median TPOT ({tpot!r})")
    return result, problems


def _same_rate(recorded, planned):
    try:
        return math.isclose(float(recorded), float(planned), rel_tol=0, abs_tol=1e-9)
    except (TypeError, ValueError):
        return False


def _load_all(runs):
    """Check every run first, then stop once with the full list of problems."""
    results, problems = {}, []
    for run in runs:
        result, found = check_result(run)
        problems += found
        results[run.name] = result
    if problems:
        raise SelectionError("cannot choose from incomplete or invalid data:\n  " + "\n  ".join(problems))
    return results


# ---------------------------------------------------------------- section 6: the table
def choices_to_table(levels, choices):
    """Turn one K per tested level into [start, end, K] ranges from 1 to the server limit.

    Where the choice changes between neighbouring levels a and b, the lower range ends at
    floor(sqrt(a * b)) and the next starts one above it. Neighbouring equal ranges merge.
    """
    table = []
    start = 1
    for i in range(len(levels) - 1):
        if choices[i] != choices[i + 1]:
            boundary = math.isqrt(levels[i] * levels[i + 1])
            table.append([start, boundary, choices[i]])
            start = boundary + 1
    table.append([start, bp.MAX_BATCH, choices[-1]])
    bp.check_table(table)
    return table


def build_table(results_dir=bp.RESULTS_DIR, data_dir=bp.DATA_DIR):
    """Section 6. Returns the record described in the module docstring."""
    blocks = bp.sweep_plan(data_dir=data_dir, results_dir=results_dir)
    runs = {(r.arm, int(r.condition[1:])): r for b in blocks for r in b.runs}
    results = _load_all(runs.values())

    levels, choices, rows = bp.SWEEP_CONCURRENCY, [], []
    for c in levels:
        k1, k3 = runs[("k1", c)], runs[("k3", c)]
        tpot1 = results[k1.name]["median_tpot_ms"]
        tpot3 = results[k3.name]["median_tpot_ms"]
        ratio = tpot3 / tpot1
        chosen = 3 if ratio < CHOOSE_K3_BELOW else 1
        choices.append(chosen)
        rows.append({"concurrency": c, "median_tpot_ms_k1": tpot1, "median_tpot_ms_k3": tpot3,
                     "ratio_k3_over_k1": ratio, "chosen_k": chosen,
                     "files": {"k1": {"name": k1.result_file, "sha256": _sha256(k1.result_file)},
                               "k3": {"name": k3.result_file, "sha256": _sha256(k3.result_file)}}})

    changes = sum(1 for a, b in zip(choices, choices[1:]) if a != b)
    table = choices_to_table(levels, choices)
    return {
        "step": "dynamic_sd_table",
        "rule": "docs/experiment-design.md section 6: K=3 if median TPOT(K=3)/median TPOT(K=1) < 0.95, "
                "else K=1; boundaries at floor(sqrt(a*b)); ranges 1 to 64",
        "levels": rows,
        "choices_in_level_order": choices,
        "table": table,
        "num_speculative_tokens": max(k for _, _, k in table),
        "noisy": changes > 1,
        "warning": (f"the choice changes {changes} times across the levels, so the table may be noisy. "
                    "The rule was applied as written." if changes > 1 else None),
    }


# ---------------------------------------------------------------- section 10: best static K
def pick_static_k(score):
    """Section 10's comparison, strict as written: a tie only if higher < 1.05 x lower.

    At exactly 1.05 x it is not a tie, so the lower score wins. Within a tie, K=1.
    Returns (K, reason).
    """
    low, high = min(score.values()), max(score.values())
    if high < TIE_FACTOR * low:
        return 1, "the two scores are within 5%, so K=1 is chosen"
    if score["k1"] < score["k3"]:
        return 1, "K=1 has the lower score by 5% or more"
    return 3, "K=3 has the lower score by 5% or more"


def choose_static_k(capacity, table, results_dir=bp.RESULTS_DIR, data_dir=bp.DATA_DIR):
    """Section 10. `table` is the frozen Dynamic SD table (the plan needs it, the score does not)."""
    blocks = bp.measured_plan("profile", capacity, table, data_dir=data_dir, results_dir=results_dir)
    runs = {(r.arm, r.seed, r.condition): r for b in blocks for r in b.runs if r.arm in ("off", "k1", "k3")}
    results = _load_all(runs.values())

    pairs = []
    for seed in bp.SEEDS:
        for level in bp.RATE_FRACTIONS:
            tpot = {arm: results[runs[(arm, seed, level)].name]["median_tpot_ms"] for arm in ("off", "k1", "k3")}
            pairs.append({
                "seed": seed, "level": level, "rate": _value(runs[("off", seed, level)].args, "--request-rate"),
                "median_tpot_ms": tpot,
                "ratio_k1_over_off": tpot["k1"] / tpot["off"],
                "ratio_k3_over_off": tpot["k3"] / tpot["off"],
                "files": {arm: {"name": runs[(arm, seed, level)].result_file,
                                "sha256": _sha256(runs[(arm, seed, level)].result_file)}
                          for arm in ("off", "k1", "k3")}})

    score = {"k1": sum(p["ratio_k1_over_off"] for p in pairs) / len(pairs),
             "k3": sum(p["ratio_k3_over_off"] for p in pairs) / len(pairs)}
    chosen, reason = pick_static_k(score)
    return {
        "step": "best_static_k",
        "rule": "docs/experiment-design.md section 10: score(K) = mean over 9 (rate, seed) pairs of "
                "median TPOT(K) / median TPOT(off); lower wins; within 5% choose K=1",
        "capacity": capacity,
        "rates": bp.rates(capacity),
        "pairs": pairs,
        "score": score,
        "chosen_k": chosen,
        "chosen_arm": f"k{chosen}",
        "reason": reason,
    }


# ---------------------------------------------------------------- output
def write_record(record, path):
    """Save the record as JSON and return its SHA-256. The same record always gives the same bytes."""
    data = (json.dumps(record, indent=2, sort_keys=True) + "\n").encode()
    with open(path, "wb") as f:
        f.write(data)
    return hashlib.sha256(data).hexdigest()


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    try:
        if len(argv) == 3 and argv[0] == "table":
            record = build_table(results_dir=argv[1])
            out = argv[2]
        elif len(argv) == 5 and argv[0] == "static-k":
            record = choose_static_k(float(argv[2]), json.loads(argv[3]), results_dir=argv[1])
            out = argv[4]
        else:
            print(__doc__.split("Usage:")[1].strip())
            return 1
    except (SelectionError, bp.PlanError) as error:
        print(f"Stopped. Nothing was chosen.\n{error}")
        return 1
    digest = write_record(record, out)
    if record["step"] == "dynamic_sd_table":
        print(f"Table: {json.dumps(record['table'])}")
        if record["warning"]:
            print(f"Warning: {record['warning']}")
    else:
        print(f"Scores: K=1 {record['score']['k1']:.4f}, K=3 {record['score']['k3']:.4f}. "
              f"Chosen: K={record['chosen_k']} ({record['reason']}).")
    print(f"Saved {out}  sha256 {digest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
