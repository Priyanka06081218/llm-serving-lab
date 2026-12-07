"""Checks for scripts/select_policy.py, on made-up result files only. CPU only."""
import json
import pathlib

import pytest

import bench_plan as bp
import select_policy as sp

TABLE = [[1, 22, 3], [23, 64, 1]]
CAPACITY = 6.0


def fake_result(run, tpot=30.0, **override):
    """A result file shaped like vllm bench serve's, matching the planned run."""
    args = run.args
    n = int(args[args.index("--num-prompts") + 1])
    rate = args[args.index("--request-rate") + 1]
    conc = int(args[args.index("--max-concurrency") + 1]) if "--max-concurrency" in args else None
    result = {"num_prompts": n, "completed": n, "failed": 0, "errors": [""] * n,
              "max_concurrency": conc, "request_rate": rate if rate == "inf" else float(rate),
              "burstiness": 1.0, "median_tpot_ms": tpot}
    result.update(override)
    path = pathlib.Path(run.result_file)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result))


# ---------------------------------------------------------------- sweep fixtures
def write_sweep(tmp_path, ratios, k1_tpot=30.0, override=None):
    """ratios[c] = median TPOT of K=3 / median TPOT of K=1 at concurrency c."""
    override = override or {}
    for block in bp.sweep_plan(results_dir=str(tmp_path)):
        for run in block.runs:
            c = int(run.condition[1:])
            tpot = k1_tpot if run.arm == "k1" else k1_tpot * ratios[c]
            fake_result(run, tpot=tpot, **override.get((run.arm, c), {}))
    return str(tmp_path)


def ratios_for(choices, k3_good=0.80, k3_bad=1.10):
    return {c: (k3_good if k == 3 else k3_bad) for c, k in zip(bp.SWEEP_CONCURRENCY, choices)}


def test_the_section_6_example_gives_its_table(tmp_path):
    record = sp.build_table(write_sweep(tmp_path, ratios_for([3, 3, 3, 3, 3, 1, 1])))
    assert record["table"] == [[1, 22, 3], [23, 64, 1]]
    assert record["num_speculative_tokens"] == 3
    assert record["noisy"] is False and record["warning"] is None


def test_all_k1_and_all_k3():
    assert sp.choices_to_table(bp.SWEEP_CONCURRENCY, [1] * 7) == [[1, 64, 1]]
    assert sp.choices_to_table(bp.SWEEP_CONCURRENCY, [3] * 7) == [[1, 64, 3]]


@pytest.mark.parametrize(("choices", "table"), [
    ([3, 1, 1, 1, 1, 1, 1], [[1, 1, 3], [2, 64, 1]]),               # floor(sqrt(1*2)) = 1
    ([3, 3, 3, 1, 1, 1, 1], [[1, 5, 3], [6, 64, 1]]),               # floor(sqrt(4*8)) = 5
    ([3, 3, 3, 3, 3, 3, 1], [[1, 45, 3], [46, 64, 1]]),             # floor(sqrt(32*64)) = 45
    ([1, 1, 3, 3, 3, 3, 3], [[1, 2, 1], [3, 64, 3]]),               # floor(sqrt(2*4)) = 2
])
def test_boundaries_use_the_floor_of_the_geometric_midpoint(choices, table):
    assert sp.choices_to_table(bp.SWEEP_CONCURRENCY, choices) == table


def test_alternating_choices_are_kept_and_flagged_as_noisy(tmp_path):
    record = sp.build_table(write_sweep(tmp_path, ratios_for([3, 3, 1, 3, 3, 1, 1])))
    assert record["table"] == [[1, 2, 3], [3, 5, 1], [6, 22, 3], [23, 64, 1]]
    assert record["noisy"] is True and "2 times" not in record["warning"]
    assert "3 times" in record["warning"]


@pytest.mark.parametrize(("ratio", "chosen"), [(0.9499, 3), (0.95, 1), (0.9501, 1), (1.2, 1), (0.5, 3)])
def test_the_095_edge(tmp_path, ratio, chosen):
    record = sp.build_table(write_sweep(tmp_path, {c: ratio for c in bp.SWEEP_CONCURRENCY}, k1_tpot=100.0))
    assert record["choices_in_level_order"] == [chosen] * 7


def test_the_record_keeps_every_level_and_file_checksum(tmp_path):
    record = sp.build_table(write_sweep(tmp_path, ratios_for([3, 3, 3, 3, 3, 1, 1])))
    assert [row["concurrency"] for row in record["levels"]] == bp.SWEEP_CONCURRENCY
    row = record["levels"][0]
    assert row["median_tpot_ms_k1"] == 30.0 and row["ratio_k3_over_k1"] == pytest.approx(0.8)
    assert len(row["files"]["k3"]["sha256"]) == 64


def test_the_table_passes_piece_2s_check(tmp_path):
    record = sp.build_table(write_sweep(tmp_path, ratios_for([3, 1, 3, 1, 3, 1, 3])))
    bp.check_table(record["table"])
    assert json.loads(bp.spec_config("dynamic", record["table"]))["num_speculative_tokens_per_batch_size"] == record["table"]


@pytest.mark.parametrize(("arm_c", "override", "message"), [
    (("k3", 16), {"failed": 1}, "failed requests"),
    (("k3", 16), {"completed": 63}, "63 of 64"),
    (("k1", 1), {"errors": ["timeout"] + [""] * 31}, "request errors"),
    (("k1", 64), {"median_tpot_ms": None}, "no valid median TPOT"),
    (("k1", 64), {"median_tpot_ms": 0.0}, "no valid median TPOT"),
    (("k1", 64), {"median_tpot_ms": float("nan")}, "no valid median TPOT"),
    (("k3", 8), {"max_concurrency": 16}, "max concurrency 16"),
    (("k3", 8), {"num_prompts": 33}, "33 prompts"),
])
def test_bad_sweep_data_stops_the_table(tmp_path, arm_c, override, message):
    results = write_sweep(tmp_path, ratios_for([3] * 7), override={arm_c: override})
    with pytest.raises(sp.SelectionError, match=message):
        sp.build_table(results)


def test_a_missing_sweep_file_stops_the_table_and_nothing_is_filled_in(tmp_path):
    results = write_sweep(tmp_path, ratios_for([3] * 7))
    pathlib.Path(results, "profile", "profile_sweep_k3_c032_s0.json").unlink()
    with pytest.raises(sp.SelectionError, match="missing"):
        sp.build_table(results)


def test_every_problem_is_listed_not_only_the_first(tmp_path):
    results = write_sweep(tmp_path, ratios_for([3] * 7),
                          override={("k1", 1): {"failed": 2}, ("k3", 64): {"completed": 200}})
    with pytest.raises(sp.SelectionError) as stop:
        sp.build_table(results)
    assert "k1_c001" in str(stop.value) and "k3_c064" in str(stop.value)


# ---------------------------------------------------------------- best static K fixtures
def write_profile(tmp_path, k1=0.80, k3=0.70, off=40.0, override=None):
    """k1 and k3 are TPOT ratios to off, either one number or a function of (seed, level)."""
    override = override or {}
    for block in bp.measured_plan("profile", CAPACITY, TABLE, results_dir=str(tmp_path)):
        for run in block.runs:
            if run.arm == "dynamic":
                continue
            factor = {"off": 1.0, "k1": k1, "k3": k3}[run.arm]
            factor = factor(run.seed, run.condition) if callable(factor) else factor
            fake_result(run, tpot=off * factor, **override.get((run.arm, run.seed, run.condition), {}))
    return str(tmp_path)


def test_k3_wins_when_clearly_lower(tmp_path):
    record = sp.choose_static_k(CAPACITY, TABLE, write_profile(tmp_path, k1=0.80, k3=0.70))
    assert record["chosen_k"] == 3 and record["chosen_arm"] == "k3"
    assert record["score"] == {"k1": pytest.approx(0.80), "k3": pytest.approx(0.70)}


def test_k1_wins_when_clearly_lower(tmp_path):
    assert sp.choose_static_k(CAPACITY, TABLE, write_profile(tmp_path, k1=0.70, k3=0.80))["chosen_k"] == 1


@pytest.mark.parametrize(("k3", "chosen"), [(0.99, 1), (0.96, 1), (0.9524, 1), (0.9523, 3), (0.952, 3), (0.90, 3)])
def test_the_5_percent_tie_goes_to_k1(tmp_path, k3, chosen):
    # K=1 scores 1.0. It is a tie (so K=1) while 1.0 < 1.05 x K=3's score, i.e. while K=3's
    # score is above 1 / 1.05 = 0.95238... Below that, K=3 is lower by 5% or more and wins.
    record = sp.choose_static_k(CAPACITY, TABLE, write_profile(tmp_path, k1=1.0, k3=k3))
    assert record["chosen_k"] == chosen


@pytest.mark.parametrize(("score", "chosen"), [
    ({"k1": 1.05, "k3": 1.0}, 3),        # exactly 1.05 x: not a tie, the lower score (K=3) wins
    ({"k1": 1.0, "k3": 1.05}, 1),        # exactly 1.05 x the other way: K=1 is lower anyway
    ({"k1": 1.0499, "k3": 1.0}, 1),      # just inside 5%: a tie, so K=1
    ({"k1": 1.0, "k3": 1.0}, 1),         # equal: a tie, so K=1
])
def test_the_tie_comparison_is_strict_at_exactly_5_percent(score, chosen):
    assert sp.pick_static_k(score)[0] == chosen


def test_the_record_keeps_all_nine_pairs(tmp_path):
    k3 = lambda seed, level: 0.6 + 0.1 * seed + (0.05 if level == "heavy" else 0.0)  # noqa: E731
    record = sp.choose_static_k(CAPACITY, TABLE, write_profile(tmp_path, k1=0.9, k3=k3))
    pairs = record["pairs"]
    assert len(pairs) == 9
    assert {(p["seed"], p["level"]) for p in pairs} == {(s, lv) for s in bp.SEEDS for lv in bp.RATE_FRACTIONS}
    assert record["score"]["k3"] == pytest.approx(sum(p["ratio_k3_over_off"] for p in pairs) / 9)
    assert all(len(p["files"][arm]["sha256"]) == 64 for p in pairs for arm in ("off", "k1", "k3"))
    assert record["rates"] == bp.rates(CAPACITY)


@pytest.mark.parametrize(("key", "override", "message"), [
    (("off", 1, "heavy"), {"failed": 3}, "failed requests"),
    (("k1", 0, "light"), {"completed": 239}, "239 of 240"),
    (("k3", 2, "moderate"), {"median_tpot_ms": -1}, "no valid median TPOT"),
    (("k3", 2, "moderate"), {"request_rate": 9.9}, "request rate 9.9"),
    (("k1", 1, "heavy"), {"max_concurrency": 64}, "client concurrency limit"),
])
def test_bad_profile_data_stops_the_choice(tmp_path, key, override, message):
    with pytest.raises(sp.SelectionError, match=message):
        sp.choose_static_k(CAPACITY, TABLE, write_profile(tmp_path, override={key: override}))


def test_a_missing_profile_file_stops_the_choice(tmp_path):
    results = write_profile(tmp_path)
    pathlib.Path(results, "profile", "profile_measured_off_s2_light.json").unlink()
    with pytest.raises(sp.SelectionError, match="missing"):
        sp.choose_static_k(CAPACITY, TABLE, results)


def test_dynamic_sd_results_are_not_needed_for_the_static_choice(tmp_path):
    results = write_profile(tmp_path)
    assert not list(pathlib.Path(results, "profile").glob("*dynamic*"))
    assert sp.choose_static_k(CAPACITY, TABLE, results)["chosen_k"] in (1, 3)


# ---------------------------------------------------------------- output and command line
def test_records_are_saved_with_the_same_bytes_every_time(tmp_path):
    record = sp.build_table(write_sweep(tmp_path / "r", ratios_for([3, 3, 3, 3, 3, 1, 1])))
    first = sp.write_record(record, tmp_path / "a.json")
    second = sp.write_record(record, tmp_path / "b.json")
    assert first == second and (tmp_path / "a.json").read_bytes() == (tmp_path / "b.json").read_bytes()


def test_main_writes_a_table_and_refuses_bad_data(tmp_path, capsys):
    results = write_sweep(tmp_path / "r", ratios_for([3, 3, 3, 3, 3, 1, 1]))
    assert sp.main(["table", results, str(tmp_path / "table.json")]) == 0
    assert "[[1, 22, 3], [23, 64, 1]]" in capsys.readouterr().out
    pathlib.Path(results, "profile", "profile_sweep_k1_c004_s0.json").unlink()
    assert sp.main(["table", results, str(tmp_path / "again.json")]) == 1
    assert "Nothing was chosen" in capsys.readouterr().out
    assert not (tmp_path / "again.json").exists()


def test_main_chooses_a_static_k(tmp_path, capsys):
    results = write_profile(tmp_path / "r", k1=0.8, k3=0.7)
    assert sp.main(["static-k", results, str(CAPACITY), json.dumps(TABLE), str(tmp_path / "k.json")]) == 0
    assert "Chosen: K=3" in capsys.readouterr().out
