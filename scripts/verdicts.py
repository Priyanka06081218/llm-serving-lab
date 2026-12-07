"""Turn saved measured runs into verdicts (docs/experiment-design.md, section 9).

For each workload x rate x reference, it compares Dynamic SD with the reference on
the same seeds. For each seed s:

    d(s) = (Dynamic SD value - reference value) / reference value

for median TPOT (the primary metric) and median TTFT (the guard). Positive means
Dynamic SD is slower. Then it applies the fixed rules:

  3 seeds  HURTS: all 3 TPOT > +5%, or all 3 TTFT > +5%
           HELPS: all 3 TPOT < -5%, and all 3 TTFT <= +5%
           otherwise NO CLEAR DIFFERENCE
  escalation (held-out only): a NO CLEAR DIFFERENCE that straddles a line (on one metric,
           at least one difference beyond the line and at least one not; lines +5% and
           -5% for TPOT, +5% for TTFT) needs seeds 3 and 4
  5 seeds  HURTS: on TPOT or TTFT, at least 4 of 5 > +5% and their mean > +5%
           HELPS: at least 4 of 5 TPOT < -5% with mean < -5%, and at least 4 of 5
                  TTFT <= +5% with mean <= +5%
           otherwise NO CLEAR DIFFERENCE
  any failed request in a compared run: NOT JUDGED - FAILED REQUESTS (no verdict, not escalated)

This is a fixed, descriptive rule, not a significance test. Goodput, the good share,
p90s and the count of requests with 1 or fewer output tokens are reported for every run
and never change a verdict.

It only reads saved files. A missing result, a run that stopped early, a run made with
other settings, or a missing median stops the whole step with a list of every problem.

Usage:
  python scripts/verdicts.py WORKLOAD RESULTS_DIR CAPACITY TABLE_RECORD STATIC_K_RECORD OUT.json
TABLE_RECORD and STATIC_K_RECORD are the JSON files select_policy.py wrote.
"""
import json
import math
import sys

import bench_plan as bp
from select_policy import SelectionError, _same_rate, _value, write_record

MARGIN = 0.05
HELPS, HURTS, UNCLEAR = "HELPS", "HURTS", "NO CLEAR DIFFERENCE"
NOT_JUDGED = "NOT JUDGED — FAILED REQUESTS"
NEEDS_ESCALATION = "NEEDS ESCALATION"     # not a verdict: seeds 3 and 4 still have to run


# ---------------------------------------------------------------- reading one run
def _finite_positive(x):
    return isinstance(x, (int, float)) and math.isfinite(x) and x > 0


def read_run(run):
    """Read one measured result. Returns (summary, problems).

    Failed requests are not a problem here: they are counted, and the verdict step
    turns them into NOT JUDGED. Anything else wrong with the file is a problem.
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
    completed, failed = result.get("completed"), result.get("failed")
    if result.get("num_prompts") != planned:
        problems.append(f"{run.name}: {result.get('num_prompts')} prompts, planned {planned}")
    if not isinstance(completed, int) or not isinstance(failed, int) or completed + failed != planned:
        problems.append(f"{run.name}: {completed} completed + {failed} failed is not the {planned} planned")
    if result.get("max_concurrency") is not None:
        problems.append(f"{run.name}: has a client concurrency limit, planned none")
    if not _same_rate(result.get("request_rate"), _value(run.args, "--request-rate")):
        problems.append(f"{run.name}: request rate {result.get('request_rate')}, "
                        f"planned {_value(run.args, '--request-rate')}")
    for key in ("median_tpot_ms", "median_ttft_ms"):
        if not _finite_positive(result.get(key)):
            problems.append(f"{run.name}: no valid {key} ({result.get(key)!r})")
    if problems:
        return None, problems

    errors = result.get("errors") or [""] * planned
    output_lens = result.get("output_lens") or []
    goodput, duration = result.get("request_goodput"), result.get("duration")
    good = round(goodput * duration) if goodput is not None and duration else None
    summary = {
        "name": run.name, "arm": run.arm, "seed": run.seed, "level": run.condition,
        "file": run.result_file,
        "offered_rate": float(_value(run.args, "--request-rate")),
        "achieved_rate": result.get("request_throughput"),
        "completed": completed, "failed": failed,
        "failure_types": sorted({e.strip().splitlines()[-1][:120] for e in errors if e and e.strip()}),
        "median_tpot_ms": result["median_tpot_ms"], "p90_tpot_ms": result.get("p90_tpot_ms"),
        "median_ttft_ms": result["median_ttft_ms"], "p90_ttft_ms": result.get("p90_ttft_ms"),
        "median_e2el_ms": result.get("median_e2el_ms"),
        "goodput": goodput,
        "good_share": (good / completed) if good is not None and completed else None,
        "one_token_or_less": sum(1 for e, n in zip(errors, output_lens) if not (e and e.strip()) and n <= 1),
    }
    return summary, []


# ---------------------------------------------------------------- the rules
def differences(dyn, ref, metric):
    """Paired relative differences, seed by seed, in the order of the seeds given."""
    return [(d[metric] - r[metric]) / r[metric] for d, r in zip(dyn, ref)]


def verdict_3(tpot, ttft):
    if all(x > MARGIN for x in tpot) or all(x > MARGIN for x in ttft):
        return HURTS
    if all(x < -MARGIN for x in tpot) and all(x <= MARGIN for x in ttft):
        return HELPS
    return UNCLEAR


def straddles(tpot, ttft):
    """Which lines the 3-seed differences straddle. Empty means no escalation."""
    found = []
    for name, values, line, beyond in (("TPOT +5%", tpot, MARGIN, lambda x: x > MARGIN),
                                       ("TPOT -5%", tpot, -MARGIN, lambda x: x < -MARGIN),
                                       ("TTFT +5%", ttft, MARGIN, lambda x: x > MARGIN)):
        hits = sum(1 for x in values if beyond(x))
        if 0 < hits < len(values):
            found.append(name)
    return found


def verdict_5(tpot, ttft):
    def mean(v):
        return sum(v) / len(v)

    def worse(values):
        return sum(1 for x in values if x > MARGIN) >= 4 and mean(values) > MARGIN

    if worse(tpot) or worse(ttft):
        return HURTS
    if (sum(1 for x in tpot if x < -MARGIN) >= 4 and mean(tpot) < -MARGIN
            and sum(1 for x in ttft if x <= MARGIN) >= 4 and mean(ttft) <= MARGIN):
        return HELPS
    return UNCLEAR


# ---------------------------------------------------------------- one workload
def judge(workload, capacity, table, best_arm, results_dir=bp.RESULTS_DIR, data_dir=bp.DATA_DIR):
    """All verdicts for one workload. Returns the record that gets saved."""
    if best_arm not in bp.STATIC_K:
        raise SelectionError(f"the best static arm must be k1 or k3, not {best_arm!r}")
    plan = bp.measured_plan(workload, capacity, table, data_dir=data_dir, results_dir=results_dir)
    runs = {(r.arm, r.seed, r.condition): r for b in plan for r in b.runs}

    summaries, problems = {}, []
    for key, run in runs.items():
        summary, found = read_run(run)
        problems += found
        summaries[key] = summary
    if problems:
        raise SelectionError("cannot judge from incomplete or invalid data:\n  " + "\n  ".join(problems))

    references = {"off": "off", "best_static": best_arm}
    conditions, escalations = [], {}
    for level in bp.RATE_FRACTIONS:
        for ref_label, ref_arm in references.items():
            cond = _judge_condition(workload, level, ref_label, ref_arm, summaries, capacity, table,
                                    results_dir, data_dir)
            conditions.append(cond)
            if cond["status"] == NEEDS_ESCALATION:
                escalations.setdefault(level, []).append(ref_arm)

    return {
        "step": "verdicts",
        "rule": "docs/experiment-design.md section 9",
        "workload": workload,
        "in_sample": workload == "profile",
        "capacity": capacity,
        "rates": bp.rates(capacity),
        "table": table,
        "references": references,
        "conditions": conditions,
        "escalation_needed": [{"level": lv, "references": refs} for lv, refs in escalations.items()],
        "complete": not escalations,
        "runs": [summaries[k] for k in sorted(summaries, key=lambda k: (k[1], k[0], k[2]))],
    }


def _judge_condition(workload, level, ref_label, ref_arm, summaries, capacity, table, results_dir, data_dir):
    dyn = [summaries[("dynamic", s, level)] for s in bp.SEEDS]
    ref = [summaries[(ref_arm, s, level)] for s in bp.SEEDS]
    cond = {"level": level, "reference": ref_label, "reference_arm": ref_arm, "seeds": list(bp.SEEDS),
            "escalated": False, "straddles": [], "runs": [r["name"] for r in dyn + ref]}

    failed = sum(r["failed"] for r in dyn + ref)
    tpot, ttft = differences(dyn, ref, "median_tpot_ms"), differences(dyn, ref, "median_ttft_ms")
    cond.update(failed_requests=failed, tpot_differences=tpot, ttft_differences=ttft)
    if failed:
        cond["status"] = NOT_JUDGED
        return cond

    cond["status"] = verdict_3(tpot, ttft)
    if cond["status"] != UNCLEAR or workload != "heldout":
        return cond
    cond["straddles"] = straddles(tpot, ttft)
    if not cond["straddles"]:
        return cond

    # Escalation: seeds 3 and 4 for Dynamic SD and this reference at this rate.
    extra = {(b.arm, b.runs[0].seed): b.runs[0]
             for b in bp.escalation_plan(level, [ref_arm], capacity, table, data_dir=data_dir,
                                         results_dir=results_dir)}
    read = {key: read_run(run) for key, run in extra.items()}
    if any(problems for _, problems in read.values()):
        missing = [p for _, problems in read.values() for p in problems]
        if all("missing" in p for p in missing):
            cond["status"] = NEEDS_ESCALATION
            return cond
        raise SelectionError("cannot judge the escalation runs:\n  " + "\n  ".join(missing))

    seeds = list(bp.SEEDS) + list(bp.ESCALATION_SEEDS)
    dyn5 = dyn + [read[("dynamic", s)][0] for s in bp.ESCALATION_SEEDS]
    ref5 = ref + [read[(ref_arm, s)][0] for s in bp.ESCALATION_SEEDS]
    tpot5, ttft5 = differences(dyn5, ref5, "median_tpot_ms"), differences(dyn5, ref5, "median_ttft_ms")
    failed5 = sum(r["failed"] for r in dyn5 + ref5)
    cond.update(seeds=seeds, escalated=True, runs=[r["name"] for r in dyn5 + ref5],
                failed_requests=failed5, tpot_differences=tpot5, ttft_differences=ttft5,
                escalation_runs=[r for r in (read[k][0] for k in sorted(read))])
    cond["status"] = NOT_JUDGED if failed5 else verdict_5(tpot5, ttft5)
    return cond


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 6:
        print(__doc__.split("Usage:")[1].strip())
        return 1
    workload, results_dir, capacity, table_record, static_record, out = argv
    try:
        with open(table_record) as f:
            table = json.load(f)["table"]
        with open(static_record) as f:
            best_arm = json.load(f)["chosen_arm"]
        record = judge(workload, float(capacity), table, best_arm, results_dir=results_dir)
    except (SelectionError, bp.PlanError, OSError, KeyError, ValueError) as error:
        print(f"Stopped. No verdicts were written.\n{error}")
        return 1
    digest = write_record(record, out)
    for cond in record["conditions"]:
        label = " (escalated)" if cond["escalated"] else ""
        print(f"{workload:8} {cond['level']:9} vs {cond['reference_arm']:4}: {cond['status']}{label}")
    for item in record["escalation_needed"]:
        print(f"Escalation needed at {item['level']} for {', '.join(item['references'])}: run seeds 3 and 4.")
    print(f"Saved {out}  sha256 {digest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
