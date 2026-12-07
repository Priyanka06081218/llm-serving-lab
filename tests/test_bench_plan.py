"""Checks for scripts/bench_plan.py. CPU only; nothing here starts a server."""
import json
import pathlib

import pytest
import yaml

import bench_plan as bp
import make_prompt_files as mpf

ROOT = pathlib.Path(__file__).resolve().parent.parent
TABLE = [[1, 22, 3], [23, 64, 1]]           # the example in section 6
CAPACITY = 6.25


def value(args, flag):
    """The value after a flag in an argument list."""
    return args[args.index(flag) + 1]


def all_runs(blocks):
    return [run for block in blocks for run in block.runs]


def full_plan():
    """Everything the two sessions could run, including every possible escalation."""
    blocks = bp.capacity_plan("profile") + bp.sweep_plan() + bp.measured_plan("profile", CAPACITY, TABLE)
    blocks += bp.capacity_plan("heldout") + bp.measured_plan("heldout", CAPACITY, TABLE)
    for level in bp.RATE_FRACTIONS:
        blocks += bp.escalation_plan(level, ["off", "k1", "k3"], CAPACITY, TABLE)
    return blocks


# ---------------------------------------------------------------- rates and counts
@pytest.mark.parametrize(("raw", "expected"), [
    (1.25, "1.3"), (1.24, "1.2"), (0.35, "0.4"), (3.05, "3.1"), (0.04, "0.1"), (0.0001, "0.1"), (5.0, "5.0")])
def test_rates_round_to_the_nearest_tenth_with_halves_up(raw, expected):
    assert str(bp.round_rate(raw)) == expected


def test_rates_from_capacity():
    assert bp.rates(6.0) == {"light": "1.2", "moderate": "3.0", "heavy": "5.1"}
    assert bp.rates(6.25) == {"light": "1.3", "moderate": "3.1", "heavy": "5.3"}
    assert bp.rates(1.75) == {"light": "0.4", "moderate": "0.9", "heavy": "1.5"}   # 0.35 and 0.875
    with pytest.raises(bp.PlanError):
        bp.rates(0)


def test_sweep_prompt_counts_follow_the_formula():
    counts = {run.condition: value(run.args, "--num-prompts") for run in all_runs(bp.sweep_plan()) if run.arm == "k1"}
    assert counts == {"c001": "32", "c002": "32", "c004": "32", "c008": "32",
                      "c016": "64", "c032": "128", "c064": "240"}


# ---------------------------------------------------------------- pairing
@pytest.mark.parametrize("workload", ["profile", "heldout"])
def test_every_arm_gets_the_same_prompt_file_and_seed_for_a_given_seed(workload):
    runs = all_runs(bp.measured_plan(workload, CAPACITY, TABLE))
    for seed in bp.SEEDS:
        seed_runs = [r for r in runs if r.seed == seed]
        assert {r.arm for r in seed_runs} == set(bp.ARMS)
        expected_file = f"{bp.DATA_DIR}/{mpf.file_name(workload, seed)}"
        for run in seed_runs:
            assert run.prompt_file == expected_file
            assert value(run.args, "--dataset-path") == expected_file
            assert value(run.args, "--seed") == str(seed)


def test_the_arms_differ_only_in_the_result_name_for_one_seed_and_rate():
    runs = all_runs(bp.measured_plan("heldout", CAPACITY, TABLE))
    for seed in bp.SEEDS:
        for level in bp.RATE_FRACTIONS:
            group = [r for r in runs if r.seed == seed and r.condition == level]
            stripped = {tuple(a for a in r.args if a not in (r.name + ".json",)) for r in group}
            assert len(group) == 4 and len(stripped) == 1


def test_the_rates_are_the_same_for_every_arm_and_seed_of_a_workload():
    runs = all_runs(bp.measured_plan("profile", CAPACITY, TABLE))
    for level, rate in bp.rates(CAPACITY).items():
        assert {value(r.args, "--request-rate") for r in runs if r.condition == level} == {rate}


# ---------------------------------------------------------------- the frozen settings
def test_every_command_keeps_the_frozen_settings():
    for run in all_runs(full_plan()):
        a = run.args
        assert a[:3] == ["vllm", "bench", "serve"]
        assert "--disable-shuffle" in a and "--no-oversample" in a and "--save-detailed" in a
        assert value(a, "--temperature") == "0"
        assert json.loads(value(a, "--extra-body")) == {"chat_template_kwargs": {"enable_thinking": False}}
        assert value(a, "--num-warmups") == "8"
        assert value(a, "--output-len") == "256" and value(a, "--spec-bench-output-len") == "256"
        assert a[a.index("--goodput") + 1:a.index("--goodput") + 3] == ["ttft:1000", "tpot:50"]
        assert value(a, "--model") == "Qwen/Qwen3-8B"


def test_open_loop_runs_have_no_client_concurrency_limit():
    for run in all_runs(full_plan()):
        if run.kind in ("measured", "escalation"):
            assert "--max-concurrency" not in run.args
            assert value(run.args, "--burstiness") == "1.0"
            assert value(run.args, "--request-rate") != "inf"
            assert value(run.args, "--num-prompts") == "240"


def test_closed_loop_runs_keep_their_concurrency_limit():
    for run in all_runs(bp.capacity_plan("profile") + bp.sweep_plan()):
        assert value(run.args, "--request-rate") == "inf"
        assert value(run.args, "--max-concurrency") == str(int(run.condition[1:]))
        assert run.seed == 0 and run.prompt_file.endswith("profile_seed0.jsonl")
    cap = all_runs(bp.capacity_plan("heldout"))[0]
    assert cap.arm == "off" and value(cap.args, "--max-concurrency") == "64"
    assert value(cap.args, "--num-prompts") == "240" and cap.prompt_file.endswith("heldout_seed0.jsonl")


def test_bench_args_refuses_open_and_closed_at_once():
    with pytest.raises(bp.PlanError):
        bp.bench_args(prompt_file="x", seed=0, num_prompts=1, result_dir="d", result_name="n", rate=1, concurrency=1)
    with pytest.raises(bp.PlanError):
        bp.bench_args(prompt_file="x", seed=0, num_prompts=1, result_dir="d", result_name="n")


# ---------------------------------------------------------------- order
def test_arm_order_matches_section_8():
    assert bp.arm_order(0) == ["off", "k1", "k3", "dynamic"]
    assert bp.arm_order(1) == ["k1", "k3", "dynamic", "off"]
    assert bp.arm_order(2) == ["k3", "dynamic", "off", "k1"]


def test_servers_follow_the_arm_order_and_each_runs_light_moderate_heavy():
    blocks = bp.measured_plan("profile", CAPACITY, TABLE)
    assert len(blocks) == 12 and len(all_runs(blocks)) == 36
    assert [b.arm for b in blocks] == bp.arm_order(0) + bp.arm_order(1) + bp.arm_order(2)
    for block in blocks:
        assert [r.condition for r in block.runs] == ["light", "moderate", "heavy"]
        assert {r.arm for r in block.runs} == {block.arm}


def test_escalation_runs_two_arms_at_one_rate_on_seeds_3_and_4():
    blocks = bp.escalation_plan("heavy", ["k3"], CAPACITY, TABLE)
    assert [(b.arm, b.runs[0].seed) for b in blocks] == [("dynamic", 3), ("k3", 3), ("k3", 4), ("dynamic", 4)]
    for block in blocks:
        (run,) = block.runs
        assert run.workload == "heldout" and run.condition == "heavy"
        assert value(run.args, "--request-rate") == bp.rates(CAPACITY)["heavy"]
        assert run.prompt_file.endswith(f"heldout_seed{run.seed}.jsonl")
    with pytest.raises(bp.PlanError):
        bp.escalation_plan("heavy", ["dynamic"], CAPACITY, TABLE)
    with pytest.raises(bp.PlanError):
        bp.escalation_plan("heavy", [], CAPACITY, TABLE)


def test_dynamic_sd_runs_once_when_both_references_are_escalated_at_one_rate():
    blocks = bp.escalation_plan("moderate", ["off", "k1"], CAPACITY, TABLE)
    arms = [(b.arm, b.runs[0].seed) for b in blocks]
    assert sorted(arms) == sorted([(a, s) for a in ("dynamic", "off", "k1") for s in (3, 4)])


# ---------------------------------------------------------------- names
def test_every_run_has_a_unique_result_file_and_every_server_a_unique_name():
    blocks = full_plan()
    runs = all_runs(blocks)
    assert len({r.result_file for r in runs}) == len(runs)
    assert len({value(r.args, "--result-filename") for r in runs}) == len(runs)
    assert len({b.server for b in blocks}) == len(blocks)
    for run in runs:
        assert run.result_file.endswith("/" + value(run.args, "--result-filename"))
        assert run.result_file.startswith(f"{bp.RESULTS_DIR}/{run.workload}/")


def test_planning_twice_gives_identical_plans():
    assert bp.as_dicts(full_plan()) == bp.as_dicts(full_plan())


# ---------------------------------------------------------------- speculative configs
def test_static_and_dynamic_configs():
    assert bp.server_args("off") == []
    k1 = json.loads(bp.spec_config("k1"))
    assert k1 == {"model": bp.SPECULATOR, "method": "eagle3", "num_speculative_tokens": 1}
    dyn = json.loads(bp.spec_config("dynamic", TABLE))
    assert dyn["num_speculative_tokens"] == 3
    assert dyn["num_speculative_tokens_per_batch_size"] == TABLE
    only_k1 = json.loads(bp.spec_config("dynamic", [[1, 64, 1]]))
    assert only_k1["num_speculative_tokens"] == 1


def test_the_static_arms_ignore_the_table():
    assert bp.server_args("k3", TABLE) == bp.server_args("k3")


@pytest.mark.parametrize("bad", [
    [[1, 22, 3], [23, 64, 0]],          # K=0 is not evaluated
    [[1, 22, 3], [23, 64, 2]],          # K=2 was never measured
    [[2, 64, 3]],                       # must start at 1
    [[1, 40, 3], [42, 64, 1]],          # a gap
    [[1, 40, 3], [40, 64, 1]],          # an overlap
    [[1, 32, 3]],                       # must end at 64
    [],
    None])
def test_tables_outside_the_design_are_refused(bad):
    with pytest.raises(bp.PlanError):
        bp.spec_config("dynamic", bad)


# ---------------------------------------------------------------- agreement with the other files
def test_the_plan_matches_the_config():
    config = yaml.safe_load((ROOT / "configs" / "experiment.yaml").read_text())
    traffic = config["traffic"]
    assert [float(x) for x in bp.RATE_FRACTIONS.values()] == traffic["rate_fractions_of_capacity"]
    assert traffic["burstiness"] == 1.0
    assert traffic["capacity_run"]["max_concurrency"] == bp.CAPACITY_CONCURRENCY
    assert traffic["capacity_run"]["num_prompts"] == bp.PROMPTS
    assert config["table_sweep"]["concurrency"] == bp.SWEEP_CONCURRENCY
    assert config["table_sweep"]["candidate_k"] == sorted(bp.TABLE_K)
    assert config["seeds"] == bp.SEEDS and config["escalation_seeds"] == bp.ESCALATION_SEEDS
    assert config["warmups"] == bp.WARMUPS and config["dataset"]["output_len"] == bp.OUTPUT_LEN
    assert bp.GOODPUT == [f"ttft:{config['goodput_target']['ttft_ms']}", f"tpot:{config['goodput_target']['tpot_ms']}"]
    assert config["model"] == bp.MODEL and config["speculator"] == bp.SPECULATOR
    assert config["server"]["max_num_seqs"] == bp.MAX_BATCH


def test_the_plan_matches_lib_sh():
    lib = (ROOT / "scripts" / "lib.sh").read_text()
    assert f'MODEL="${{LAB_MODEL:-{bp.MODEL}}}"' in lib
    assert f'SPECULATOR="{bp.SPECULATOR}"' in lib
    assert f'PORT="${{LAB_PORT:-{bp.PORT}}}"' in lib
    assert "--max-num-seqs 64" in lib


def test_main_prints_a_plan_and_refuses_a_bad_table(capsys):
    assert bp.main(["heldout", "6.25", json.dumps(TABLE)]) == 0
    assert "12 servers, 36 runs" in capsys.readouterr().out
    assert bp.main(["heldout", "6.25", "[[1,64,2]]"]) == 1
