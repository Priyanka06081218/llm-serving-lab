"""Checks for scripts/gate_report.py. CPU only, no server needed.

The evidence here is made up (gate_fixtures.py) except the tests that read the real
session 1 logs. Those logs came from V1, so the gate must refuse them.
"""
import pathlib
import shutil

import pytest

import gate_fixtures as fx
import gate_report as gr

SESSION1 = pathlib.Path(__file__).resolve().parent.parent / "evidence" / "session1" / "logs"


def judge(root, **kwargs):
    logs, results = fx.make_evidence(str(root), **kwargs)
    started, checks = gr.run_checks(gr.Evidence(logs, results))
    return started, {i: (status, lines) for i, _, status, lines in checks}


def statuses(root, **kwargs):
    started, by_number = judge(root, **kwargs)
    return started, {i: s for i, (s, _) in by_number.items()}


NAMES = {1: "runner", 2: "prefix", 3: "budget", 4: "graph", 5: "eagle", 6: "c04", 7: "c32", 8: "failed", 9: "outputs", 10: "memory"}


def test_complete_good_evidence_passes_every_check(tmp_path):
    started, s = statuses(tmp_path)
    assert set(s.values()) == {gr.PASS}
    assert started == list(gr.ARMS)
    _, checks = gr.run_checks(gr.Evidence(str(tmp_path / "logs"), str(tmp_path / "results")))
    assert gr.overall(checks, started) == gr.PASS


def test_main_exit_codes_follow_the_result(tmp_path, capsys):
    logs, results = fx.make_evidence(str(tmp_path))
    with pytest.raises(SystemExit) as stop:
        gr.main(["--logs", logs, "--results", results])
    assert stop.value.code == 0
    assert "Result: PASS" in capsys.readouterr().out


def test_a_missing_arm_is_incomplete_not_a_pass(tmp_path, capsys):
    logs, results = fx.make_evidence(str(tmp_path), skip_arms=("k3", "dynamic"))
    with pytest.raises(SystemExit) as stop:
        gr.main(["--logs", logs, "--results", results])
    out = capsys.readouterr().out
    assert stop.value.code == 3
    assert "Arms not run yet: k3, dynamic" in out
    assert "[NOT RUN] 6." in out


# ---------------------------------------------------------------- 1 to 4: the settings
def test_check_1_fails_when_the_v2_line_is_missing(tmp_path):
    _, s = statuses(tmp_path, log_opts={"k1": {"v2": False}})
    assert s[1] == gr.FAIL


def test_check_2_fails_when_prefix_caching_is_on(tmp_path):
    _, s = statuses(tmp_path, log_opts={"off": {"prefix": True}})
    assert s[2] == gr.FAIL


def test_check_2_holds_when_the_server_still_counted_prefix_queries(tmp_path):
    _, s = statuses(tmp_path, metrics_queries={"k3": 12.0})
    assert s[2] == gr.HOLD


def test_check_3_fails_on_a_different_token_budget(tmp_path):
    _, s = statuses(tmp_path, log_opts={"k3": {"budget": 8192}})
    assert s[3] == gr.FAIL


def test_check_3_fails_when_the_resolved_scheduling_budget_differs(tmp_path):
    _, s = statuses(tmp_path, log_opts={"dynamic": {"scheduled": 1500}})
    assert s[3] == gr.FAIL


def test_check_3_holds_when_the_scheduling_line_is_missing_on_a_speculative_arm(tmp_path):
    _, s = statuses(tmp_path, log_opts={"k1": {"scheduled": None}})
    assert s[3] == gr.HOLD


def test_check_3_says_the_baseline_budget_stays_unconfirmed(tmp_path):
    _, by_number = judge(tmp_path)
    assert any("off:" in line and "unconfirmed" in line for line in by_number[3][1])


def test_check_4_holds_when_the_graph_modes_differ(tmp_path):
    _, s = statuses(tmp_path, log_opts={"dynamic": {"mode": "PIECEWISE", "captures": ("PIECEWISE",)}})
    assert s[4] == gr.HOLD


def test_check_4_fails_on_the_v1_override_warning(tmp_path):
    _, s = statuses(tmp_path, log_opts={"dynamic": {"override": True, "mode": "PIECEWISE"}})
    assert s[4] == gr.FAIL


def test_check_4_holds_when_modes_match_but_full_graphs_are_missing(tmp_path):
    only_piecewise = {"mode": "PIECEWISE", "captures": ("PIECEWISE",)}
    _, s = statuses(tmp_path, log_opts={arm: only_piecewise for arm in fx.ARMS})
    assert s[4] == gr.HOLD


# ---------------------------------------------------------------- 5 to 7: speculation
def test_check_5_fails_when_no_drafts_were_made(tmp_path):
    logs, results = fx.make_evidence(str(tmp_path))
    for when in ("before", "after"):
        (pathlib.Path(logs) / f"snap_gate_k1_c08_{when}.json").write_text('{"drafts": 0.0, "draft_tokens": 0.0, "accepted_tokens": 0.0}')
    _, checks = gr.run_checks(gr.Evidence(logs, results))
    assert {i: s for i, _, s, _ in checks}[5] == gr.FAIL


def test_check_5_fails_when_the_speculator_is_not_what_we_chose(tmp_path):
    logs, results = fx.make_evidence(str(tmp_path))
    path = pathlib.Path(logs) / "server_gate_k1.log"
    path.write_text(path.read_text().replace("num_spec_tokens=1", "num_spec_tokens=2"))
    _, checks = gr.run_checks(gr.Evidence(logs, results))
    assert {i: s for i, _, s, _ in checks}[5] == gr.FAIL


@pytest.mark.parametrize(("ratio", "verdict"), [(3.0, gr.PASS), (2.90, gr.PASS), (2.89, gr.HOLD), (1.0, gr.HOLD)])
def test_check_6_concurrency_4_threshold(tmp_path, ratio, verdict):
    _, s = statuses(tmp_path, ratios={("dynamic", "c04"): ratio})
    assert s[6] == verdict


@pytest.mark.parametrize(("ratio", "verdict"), [(1.05, gr.PASS), (1.49, gr.PASS), (1.5, gr.HOLD), (2.49, gr.HOLD), (2.5, gr.FAIL), (3.0, gr.FAIL)])
def test_check_7_concurrency_32_threshold(tmp_path, ratio, verdict):
    _, s = statuses(tmp_path, ratios={("dynamic", "c32"): ratio})
    assert s[7] == verdict


# ---------------------------------------------------------------- 8 to 10: results and resources
def test_check_8_fails_on_a_failed_request(tmp_path):
    bad = fx.result_json(64, errors=["boom"] + [""] * 63)
    _, s = statuses(tmp_path, results={("k3", "c08"): bad})
    assert s[8] == gr.FAIL


def test_check_8_fails_when_a_result_file_is_missing(tmp_path):
    logs, results = fx.make_evidence(str(tmp_path))
    (pathlib.Path(results) / "gate_dynamic_c32.json").unlink()
    _, checks = gr.run_checks(gr.Evidence(logs, results))
    assert {i: s for i, _, s, _ in checks}[8] == gr.FAIL


def test_check_9_records_agreement_without_judging_it(tmp_path):
    texts = {("k3", "c08"): fx.result_json(64, texts=[f"other {i}" for i in range(64)])}
    _, by_number = judge(tmp_path, results=texts)
    status, lines = by_number[9]
    assert status == gr.PASS
    assert any("off vs k3: 0 of 64 (0%)" in line and "not judged" in line for line in lines)


def test_check_9_does_not_judge_a_run_made_with_other_prompts(tmp_path):
    different = {("k1", "c08"): fx.result_json(64, input_lens=[7] * 64)}
    status, lines = judge(tmp_path, results=different)[1][9]
    assert status == gr.PASS
    assert any(line.startswith("k1: not compared") and "Recorded, not judged" in line for line in lines)
    assert any("off vs k3" in line for line in lines)
    assert not any("k1 vs" in line or "vs k1" in line for line in lines)


def test_check_9_records_what_differs_and_does_not_compare_truncation_across_workloads(tmp_path):
    all_capped = {("k3", "c08"): fx.result_json(64, output_lens=[256] * 64)}
    status, lines = judge(tmp_path, results=all_capped, command_extra={"k3": "--max-concurrency 2"})[1][9]
    assert status == gr.PASS      # k3 is 100% truncated, but it was run differently, so nothing is said about it
    assert any(line.startswith("k3: not compared") and "--max-concurrency: 2 vs 8" in line for line in lines)
    assert not any("more than" in line for line in lines)


def test_check_9_makes_no_comparison_when_no_two_runs_match(tmp_path):
    extras = {"k1": "--output-len 128", "k3": "--seed 1"}
    status, lines = judge(tmp_path, command_extra=extras)[1][9]
    assert status == gr.NOT_RUN
    assert any("no two runs were made the same way" in line for line in lines)
    assert any("--seed" in line or "--output-len" in line for line in lines)


def test_check_9_says_so_when_the_commands_are_not_in_the_log(tmp_path):
    logs, results = fx.make_evidence(str(tmp_path))
    (pathlib.Path(logs) / "commands.log").write_text("")
    _, checks = gr.run_checks(gr.Evidence(logs, results))
    by_number = {i: (s, lines) for i, _, s, lines in checks}
    assert by_number[9][0] == gr.NOT_RUN
    assert any("not in commands.log" in line for line in by_number[9][1])


def test_check_9_never_fails_a_run(tmp_path):
    bad = {("off", "c08"): fx.result_json(64, output_lens=[0] * 64), ("k3", "c08"): fx.result_json(64, input_lens=[1] * 64)}
    _, s = statuses(tmp_path, results=bad, command_extra={"k1": "--seed 3"})
    assert s[9] in (gr.HOLD, gr.NOT_RUN)


def test_check_9_holds_on_a_zero_token_output(tmp_path):
    zero = {("off", "c08"): fx.result_json(64, output_lens=[0] + [100] * 63)}
    _, s = statuses(tmp_path, results=zero)
    assert s[9] == gr.HOLD


def test_check_9_holds_when_truncation_differs_a_lot_between_runs(tmp_path):
    many_capped = {("k3", "c08"): fx.result_json(64, output_lens=[256] * 40 + [100] * 24)}
    _, s = statuses(tmp_path, results=many_capped)
    assert s[9] == gr.HOLD


def test_check_10_fails_on_out_of_memory(tmp_path):
    _, s = statuses(tmp_path, log_opts={"dynamic": {"oom": True}})
    assert s[10] == gr.FAIL


def test_check_10_ignores_the_traceback_vllm_prints_while_shutting_down(tmp_path):
    logs, results = fx.make_evidence(str(tmp_path))
    path = pathlib.Path(logs) / "server_gate_off.log"
    path.write_text(path.read_text() + "INFO [launcher.py:256] [shutdown] API server: shutdown triggered\n"
                    "ERROR [async_llm.py:943] Traceback (most recent call last):\n")
    _, checks = gr.run_checks(gr.Evidence(logs, results))
    assert {i: s for i, _, s, _ in checks}[10] == gr.PASS


def test_check_10_holds_when_the_kv_cache_shrinks_by_more_than_10_percent(tmp_path):
    _, s = statuses(tmp_path, log_opts={"k3": {"kv": "130,000"}})
    assert s[10] == gr.HOLD


def test_check_10_accepts_a_small_kv_cache_change(tmp_path):
    _, s = statuses(tmp_path, log_opts={"k3": {"kv": "140,000"}})
    assert s[10] == gr.PASS


# ---------------------------------------------------------------- the real session 1 logs
def session1_as_gate_logs(tmp_path):
    logs = tmp_path / "logs"
    logs.mkdir()
    for arm, name in (("off", "server_off.log"), ("k3", "server_k3.log"), ("dynamic", "server_dynamic.log")):
        shutil.copy(SESSION1 / name, logs / f"server_gate_{arm}.log")
    return gr.Evidence(str(logs), str(tmp_path / "results"))


@pytest.mark.skipif(not SESSION1.exists(), reason="session 1 evidence not in this checkout")
def test_the_session_1_v1_logs_fail_the_v2_gate(tmp_path):
    ev = session1_as_gate_logs(tmp_path)
    _, checks = gr.run_checks(ev)
    by_number = {i: s for i, _, s, _ in checks}
    assert by_number[1] == gr.FAIL   # no 'Using V2 Model Runner'
    assert by_number[2] == gr.FAIL   # prefix caching was on
    assert by_number[3] == gr.FAIL   # the token budget was not set
    assert by_number[4] == gr.FAIL   # the dynamic server printed the V1 override warning


@pytest.mark.skipif(not SESSION1.exists(), reason="session 1 evidence not in this checkout")
def test_graph_facts_read_the_real_v1_logs(tmp_path):
    ev = session1_as_gate_logs(tmp_path)
    assert gr.graph_facts(ev.server("off")) == ("FULL_AND_PIECEWISE", ["FULL", "PIECEWISE"], 0)
    assert gr.graph_facts(ev.server("dynamic")) == ("PIECEWISE", ["PIECEWISE"], 1)


@pytest.mark.skipif(not SESSION1.exists(), reason="session 1 evidence not in this checkout")
def test_resources_check_reads_the_real_kv_cache_lines(tmp_path):
    ev = session1_as_gate_logs(tmp_path)
    status, lines = gr.check_resources(ev, ev.started_arms())
    assert any("169,568" in line for line in lines)
    assert status == gr.PASS
