"""Checks for scripts/verdicts.py, on made-up result files only. CPU only."""
import json
import pathlib

import pytest

import bench_plan as bp
import verdicts as vd
from select_policy import SelectionError

TABLE = [[1, 22, 3], [23, 64, 1]]
CAPACITY = 6.0
BASE_TPOT, BASE_TTFT = 40.0, 200.0


# ---------------------------------------------------------------- the rules on their own
@pytest.mark.parametrize(("tpot", "ttft", "verdict"), [
    ([0.06, 0.07, 0.10], [0.0, 0.0, 0.0], vd.HURTS),            # TPOT worse in all 3
    ([-0.10, -0.10, -0.10], [0.06, 0.08, 0.09], vd.HURTS),      # better TPOT, but TTFT worse in all 3
    ([-0.06, -0.10, -0.20], [0.05, 0.0, -0.3], vd.HELPS),       # TTFT exactly +5% still allowed
    ([-0.08, -0.08, -0.08], [0.09, 0.09, 0.02], vd.UNCLEAR),    # the TTFT loophole from Decision 2
    ([0.05, 0.06, 0.07], [0.0, 0.0, 0.0], vd.UNCLEAR),          # exactly +5% is not beyond the line
    ([-0.05, -0.06, -0.07], [0.0, 0.0, 0.0], vd.UNCLEAR),       # exactly -5% is not beyond the line
    ([0.01, -0.02, 0.0], [0.0, 0.01, -0.01], vd.UNCLEAR),
])
def test_the_three_seed_rule(tpot, ttft, verdict):
    assert vd.verdict_3(tpot, ttft) == verdict


@pytest.mark.parametrize(("tpot", "ttft", "lines"), [
    ([-0.08, -0.03, -0.07], [0, 0, 0], ["TPOT -5%"]),
    ([0.08, 0.03, 0.07], [0, 0, 0], ["TPOT +5%"]),
    ([-0.08, -0.08, -0.08], [0.06, 0.01, 0.02], ["TTFT +5%"]),
    ([0.01, 0.02, 0.03], [0.0, 0.01, 0.0], []),                 # nothing beyond a line: no escalation
    ([-0.06, 0.06, 0.0], [0, 0, 0], ["TPOT +5%", "TPOT -5%"]),
])
def test_straddle_lines(tpot, ttft, lines):
    assert vd.straddles(tpot, ttft) == lines


@pytest.mark.parametrize(("tpot", "ttft", "verdict"), [
    ([0.06, 0.07, 0.08, 0.09, 0.01], [0] * 5, vd.HURTS),            # 4 of 5 and mean > 5%
    ([0.06, 0.06, 0.06, 0.06, -0.30], [0] * 5, vd.UNCLEAR),         # 4 of 5 but mean below 5%
    ([0.06, 0.07, 0.08, 0.01, 0.02], [0] * 5, vd.UNCLEAR),          # only 3 of 5
    ([0] * 5, [0.1, 0.1, 0.1, 0.1, 0.0], vd.HURTS),                  # TTFT alone can hurt
    ([-0.1, -0.1, -0.1, -0.1, 0.0], [0.0, 0.0, 0.0, 0.0, 0.2], vd.HELPS),
    ([-0.1, -0.1, -0.1, -0.1, 0.0], [0.0, 0.0, 0.0, 0.1, 0.2], vd.UNCLEAR),   # TTFT only 3 of 5 ok
    ([-0.1, -0.1, -0.1, -0.1, 0.0], [0.0, 0.0, 0.0, 0.0, 0.3], vd.UNCLEAR),   # TTFT mean above 5%
])
def test_the_five_seed_rule(tpot, ttft, verdict):
    assert vd.verdict_5(tpot, ttft) == verdict


# ---------------------------------------------------------------- made-up result files
def write_run(run, tpot, ttft, failed=0, completed=None, **override):
    n = int(run.args[run.args.index("--num-prompts") + 1])
    completed = n - failed if completed is None else completed
    result = {"num_prompts": n, "completed": completed, "failed": failed, "duration": 100.0,
              "errors": ["Timeout"] * failed + [""] * completed,
              "output_lens": [0] * failed + [1] + [120] * (completed - 1),
              "max_concurrency": None, "request_rate": float(run.args[run.args.index("--request-rate") + 1]),
              "request_throughput": completed / 100.0, "request_goodput": completed * 0.9 / 100.0,
              "median_tpot_ms": tpot, "median_ttft_ms": ttft, "p90_tpot_ms": tpot * 1.2,
              "p90_ttft_ms": ttft * 1.5, "median_e2el_ms": 5000.0}
    result.update(override)
    path = pathlib.Path(run.result_file)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result))


def write_workload(tmp_path, workload, dyn_tpot=None, dyn_ttft=None, failed=None, override=None):
    """Every non-dynamic run gets the base values. Dynamic SD's TPOT and TTFT are
    base x (1 + d), where d comes from dyn_tpot/dyn_ttft[(seed, level)] (default 0)."""
    dyn_tpot, dyn_ttft = dyn_tpot or {}, dyn_ttft or {}
    failed, override = failed or {}, override or {}
    for block in bp.measured_plan(workload, CAPACITY, TABLE, results_dir=str(tmp_path)):
        for run in block.runs:
            key = (run.arm, run.seed, run.condition)
            tpot, ttft = BASE_TPOT, BASE_TTFT
            if run.arm == "dynamic":
                tpot *= 1 + dyn_tpot.get((run.seed, run.condition), 0.0)
                ttft *= 1 + dyn_ttft.get((run.seed, run.condition), 0.0)
            write_run(run, tpot, ttft, failed=failed.get(key, 0), **override.get(key, {}))
    return str(tmp_path)


def write_escalation(results_dir, level, ref_arm, dyn_tpot, dyn_ttft=(0.0, 0.0), failed=None):
    failed = failed or {}
    for block in bp.escalation_plan(level, [ref_arm], CAPACITY, TABLE, results_dir=results_dir):
        run = block.runs[0]
        i = bp.ESCALATION_SEEDS.index(run.seed)
        if run.arm == "dynamic":
            write_run(run, BASE_TPOT * (1 + dyn_tpot[i]), BASE_TTFT * (1 + dyn_ttft[i]),
                      failed=failed.get((run.arm, run.seed), 0))
        else:
            write_run(run, BASE_TPOT, BASE_TTFT, failed=failed.get((run.arm, run.seed), 0))


def by_cond(record):
    return {(c["level"], c["reference_arm"]): c for c in record["conditions"]}


def all_levels(values):
    return {(s, lv): values[s] for s in bp.SEEDS for lv in bp.RATE_FRACTIONS}


# ---------------------------------------------------------------- whole workloads
def test_six_verdicts_per_workload_and_all_differences_are_kept(tmp_path):
    results = write_workload(tmp_path, "heldout", dyn_tpot=all_levels([-0.10, -0.12, -0.08]))
    record = vd.judge("heldout", CAPACITY, TABLE, "k3", results_dir=results)
    conds = by_cond(record)
    assert len(conds) == 6 and record["complete"] and not record["in_sample"]
    for (level, ref), cond in conds.items():
        assert cond["status"] == vd.HELPS and cond["seeds"] == [0, 1, 2]
        assert cond["tpot_differences"] == pytest.approx([-0.10, -0.12, -0.08])
        assert cond["ttft_differences"] == pytest.approx([0.0, 0.0, 0.0])
    assert {c["reference_arm"] for c in record["conditions"]} == {"off", "k3"}
    assert len(record["runs"]) == 36


def test_differences_are_paired_by_seed(tmp_path):
    # Dynamic SD is worse on seed 1 only; pairing must keep that on seed 1's slot.
    results = write_workload(tmp_path, "profile", dyn_tpot=all_levels([0.0, 0.2, 0.0]))
    cond = by_cond(vd.judge("profile", CAPACITY, TABLE, "k1", results_dir=results))[("light", "off")]
    assert cond["tpot_differences"] == pytest.approx([0.0, 0.2, 0.0])


def test_a_failed_request_withholds_the_verdict_and_is_not_escalated(tmp_path):
    results = write_workload(tmp_path, "heldout", dyn_tpot=all_levels([-0.1, -0.1, -0.1]),
                             failed={("dynamic", 2, "heavy"): 10})
    record = vd.judge("heldout", CAPACITY, TABLE, "k3", results_dir=results)
    conds = by_cond(record)
    assert conds[("heavy", "off")]["status"] == vd.NOT_JUDGED
    assert conds[("heavy", "k3")]["status"] == vd.NOT_JUDGED
    assert conds[("heavy", "off")]["failed_requests"] == 10
    assert conds[("light", "off")]["status"] == vd.HELPS
    assert record["escalation_needed"] == []
    run = next(r for r in record["runs"] if r["name"] == "heldout_measured_dynamic_s2_heavy")
    assert run["failed"] == 10 and run["failure_types"] == ["Timeout"]


def test_a_failed_reference_run_also_withholds_the_verdict(tmp_path):
    results = write_workload(tmp_path, "heldout", failed={("off", 0, "light"): 1})
    conds = by_cond(vd.judge("heldout", CAPACITY, TABLE, "k1", results_dir=results))
    assert conds[("light", "off")]["status"] == vd.NOT_JUDGED
    assert conds[("light", "k1")]["status"] == vd.UNCLEAR


def test_held_out_straddle_asks_for_escalation_and_lists_it(tmp_path):
    results = write_workload(tmp_path, "heldout", dyn_tpot={(0, "moderate"): -0.08, (1, "moderate"): -0.02,
                                                            (2, "moderate"): -0.09})
    record = vd.judge("heldout", CAPACITY, TABLE, "k3", results_dir=results)
    cond = by_cond(record)[("moderate", "off")]
    assert cond["status"] == vd.NEEDS_ESCALATION and cond["straddles"] == ["TPOT -5%"]
    assert record["complete"] is False
    assert record["escalation_needed"] == [{"level": "moderate", "references": ["off", "k3"]}]


def test_profile_conditions_are_never_escalated(tmp_path):
    results = write_workload(tmp_path, "profile", dyn_tpot={(0, "moderate"): -0.08, (1, "moderate"): -0.02,
                                                            (2, "moderate"): -0.09})
    record = vd.judge("profile", CAPACITY, TABLE, "k3", results_dir=results)
    assert by_cond(record)[("moderate", "off")]["status"] == vd.UNCLEAR
    assert record["complete"] and record["in_sample"]


def test_escalation_runs_give_a_five_seed_verdict(tmp_path):
    results = write_workload(tmp_path, "heldout", dyn_tpot={(0, "heavy"): 0.08, (1, "heavy"): 0.02,
                                                            (2, "heavy"): 0.09})
    write_escalation(results, "heavy", "off", dyn_tpot=(0.07, 0.10))
    cond = by_cond(vd.judge("heldout", CAPACITY, TABLE, "k3", results_dir=results))[("heavy", "off")]
    assert cond["escalated"] and cond["seeds"] == [0, 1, 2, 3, 4]
    assert cond["tpot_differences"] == pytest.approx([0.08, 0.02, 0.09, 0.07, 0.10])
    assert cond["status"] == vd.HURTS
    assert len(cond["runs"]) == 10


def test_escalation_with_a_failed_request_is_not_judged(tmp_path):
    results = write_workload(tmp_path, "heldout", dyn_tpot={(0, "heavy"): 0.08, (1, "heavy"): 0.02,
                                                            (2, "heavy"): 0.09})
    write_escalation(results, "heavy", "off", dyn_tpot=(0.07, 0.10), failed={("off", 4): 2})
    cond = by_cond(vd.judge("heldout", CAPACITY, TABLE, "k3", results_dir=results))[("heavy", "off")]
    assert cond["escalated"] and cond["status"] == vd.NOT_JUDGED


def test_goodput_and_short_answers_are_reported_but_never_change_a_verdict(tmp_path):
    good = write_workload(tmp_path / "a", "heldout", dyn_tpot=all_levels([-0.1, -0.1, -0.1]))
    poor = write_workload(tmp_path / "b", "heldout", dyn_tpot=all_levels([-0.1, -0.1, -0.1]),
                          override={("dynamic", s, lv): {"request_goodput": 0.0}
                                    for s in bp.SEEDS for lv in bp.RATE_FRACTIONS})
    first = vd.judge("heldout", CAPACITY, TABLE, "k3", results_dir=good)
    second = vd.judge("heldout", CAPACITY, TABLE, "k3", results_dir=poor)
    assert [c["status"] for c in first["conditions"]] == [c["status"] for c in second["conditions"]]
    run = first["runs"][0]
    assert run["good_share"] == pytest.approx(0.9) and run["one_token_or_less"] == 1
    assert run["offered_rate"] == float(bp.rates(CAPACITY)[run["level"]])


@pytest.mark.parametrize(("override", "message"), [
    ({"completed": 230}, "is not the 240 planned"),
    ({"median_ttft_ms": None}, "no valid median_ttft_ms"),
    ({"median_tpot_ms": 0}, "no valid median_tpot_ms"),
    ({"request_rate": 9.9}, "request rate 9.9"),
    ({"max_concurrency": 64}, "client concurrency limit"),
])
def test_invalid_runs_stop_the_whole_step(tmp_path, override, message):
    results = write_workload(tmp_path, "heldout", override={("k1", 1, "moderate"): override})
    with pytest.raises(SelectionError, match=message):
        vd.judge("heldout", CAPACITY, TABLE, "k3", results_dir=results)


def test_a_missing_run_stops_the_whole_step(tmp_path):
    results = write_workload(tmp_path, "heldout")
    pathlib.Path(results, "heldout", "heldout_measured_dynamic_s1_light.json").unlink()
    with pytest.raises(SelectionError, match="missing"):
        vd.judge("heldout", CAPACITY, TABLE, "k3", results_dir=results)


def test_the_best_static_arm_must_be_k1_or_k3(tmp_path):
    with pytest.raises(SelectionError):
        vd.judge("heldout", CAPACITY, TABLE, "off", results_dir=str(tmp_path))


def test_main_reads_the_records_and_prints_verdicts(tmp_path, capsys):
    results = write_workload(tmp_path / "r", "heldout", dyn_tpot=all_levels([0.1, 0.1, 0.1]))
    (tmp_path / "table.json").write_text(json.dumps({"table": TABLE}))
    (tmp_path / "k.json").write_text(json.dumps({"chosen_arm": "k1"}))
    out = tmp_path / "verdicts.json"
    assert vd.main(["heldout", results, str(CAPACITY), str(tmp_path / "table.json"),
                    str(tmp_path / "k.json"), str(out)]) == 0
    assert "heavy     vs k1  : HURTS" in capsys.readouterr().out
    assert json.loads(out.read_text())["references"] == {"off": "off", "best_static": "k1"}
