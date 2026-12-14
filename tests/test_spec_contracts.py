"""Checks for tools/spec_contracts on a CPU, against its fake vLLM server.

The point is to test the checker itself: a clean fake must give no failures, and
each deliberately broken behaviour must make the matching contract FAIL. A test
that only showed the tool runs would prove nothing about vLLM later.
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "tools", "spec_contracts"))
import checks as ck  # noqa: E402
import fake_server  # noqa: E402
import install_check  # noqa: E402
import plan  # noqa: E402
import responses  # noqa: E402
import run  # noqa: E402


def run_against(tmp_path, bugs=(), max_k=3, k_tiers=None, heavy=16):
    srv = fake_server.FakeServer(bugs=bugs, max_k=max_k)
    try:
        return run.run(srv.url, "fake", "fake", max_k, str(tmp_path), k_tiers, log=lambda *a: None,
                       heavy=heavy)
    finally:
        srv.close()


def by_status(results, status, contract=None):
    return [r for r in results if r.status == status and (contract is None or r.contract == contract)]


# ------------------------------------------------------------ a correct server
def test_clean_fake_has_no_failures_and_exercises_every_contract(tmp_path):
    res = run_against(tmp_path, k_tiers=(3, 1, 4))
    assert by_status(res, ck.FAILED) == []
    for contract in ("http_ok", "max_tokens", "stop_token_ids", "stop_string", "min_tokens",
                     "invalid_request_rejected", "usage", "choices", "stream_protocol",
                     "spec_metrics", "k_tiers"):
        assert by_status(res, ck.PASSED, contract), f"{contract} was never PASSED"
    # a stop-token request never reaches max_tokens, so that check must not claim a pass
    assert [r for r in res if r.case_id == "stop_token" and r.contract == "max_tokens"][0].status \
        == ck.NOT_EXERCISED


def test_no_speculation_server_skips_the_metrics_checks(tmp_path):
    res = run_against(tmp_path, max_k=0)
    assert by_status(res, ck.FAILED) == []
    assert not [r for r in res if r.contract == "spec_metrics"]


# ------------------------------------------------------------ one broken rule at a time
@pytest.mark.parametrize(("bug", "contract"), [
    ("overshoot_max_tokens", "max_tokens"),
    ("ignore_stop_token", "stop_token_ids"),
    ("token_after_stop_token", "stop_token_ids"),
    ("stop_string_left_in_text", "stop_string"),
    ("text_after_stop_string", "stop_string"),
    ("min_tokens_ignored", "min_tokens"),
    ("accept_invalid_min_tokens", "invalid_request_rejected"),
    ("usage_off_by_one", "usage"),
    ("no_done", "stream_protocol"),
    ("content_after_finish", "stream_protocol"),
    ("double_finish", "stream_protocol"),
    ("no_usage_event", "stream_protocol"),
    ("metrics_accepted_gt_drafted", "spec_metrics"),
])
def test_each_broken_rule_fails_its_check(tmp_path, bug, contract):
    res = run_against(tmp_path, bugs={bug})
    failed = by_status(res, ck.FAILED, contract)
    assert failed, f"{bug} did not make {contract} fail"
    assert all(r.known_issue is None for r in failed), "a new bug must not be filed as known"


def test_missing_metrics_on_stop_strings_is_reported_as_known_issue_70291(tmp_path):
    res = run_against(tmp_path, bugs={"metrics_missing_on_stop_string"})
    failed = by_status(res, ck.FAILED)
    assert failed and all(r.known_issue == "70291" for r in failed)
    report = run.report("fake", res)
    assert "New failures: 0" in report and "#70291" in report


# ------------------------------------------------------------ NOT_EXERCISED is never a pass
def resp_with(token_ids, finish="length", stop_reason=None, text=""):
    return responses.Response(http_status=200, choices=[responses.Choice(
        index=0, text=text, token_ids=token_ids, finish_reason=finish, stop_reason=stop_reason)])


def test_stop_token_never_generated_is_not_exercised():
    r = ck.check_stop_token("c", {"stop_token_ids": [999]}, resp_with([1, 2, 3]))
    assert r[0].status == ck.NOT_EXERCISED


def test_stop_string_is_judged_by_stop_reason_not_by_its_absence_from_text():
    req = {"stop": ["hello"], "include_stop_str_in_output": False}
    hit = ck.check_stop_string("c", req, resp_with([5, 6], "stop", "hello", text="abc "))
    assert hit[0].status == ck.PASSED
    missed = ck.check_stop_string("c", req, resp_with([5, 6], "length", None, text="abc "))
    assert missed[0].status == ck.NOT_EXERCISED


def test_min_tokens_without_evidence_of_an_early_stop_is_not_exercised():
    r = ck.check_min_tokens("c", {"min_tokens": 5}, resp_with([7] * 9, "length"), {1}, baseline_len=20)
    assert r[0].status == ck.NOT_EXERCISED


def test_k_tiers_without_metrics_is_not_exercised():
    empty = responses.Response(http_status=200)
    assert ck.check_k_tiers("k", [empty], [empty], 3, 1, 9, (1, 0.0), (16, 1.0))[0].status \
        == ck.NOT_EXERCISED


def drafts(per_step):
    return responses.Response(http_status=200, spec_metrics={"per_step_drafted": per_step})


def test_high_running_count_without_k1_is_a_lead_not_a_failure():
    # Code review case: 12 running at the peak, switch at 9, every step drafted 3.
    # Running is not scheduled, so this cannot show vLLM picked the wrong K.
    r = ck.check_k_tiers("k", [drafts([3] * 20)], [drafts([3] * 30)], 3, 1, 9, (1, 0.0), (12, 0.6))[0]
    assert r.status == ck.NOT_EXERCISED and "lead" in r.detail


def test_short_drafts_with_one_request_at_a_time_are_a_real_contradiction():
    # The client sent one request at a time, so no step could schedule 9: the table must give 3.
    r = ck.check_k_tiers("k", [drafts([1] * 20)], [drafts([1] * 30)], 3, 1, 9, (1, 0.0), (16, 1.0),
                         light_concurrency=1)[0]
    assert r.status == ck.FAILED


def test_a_sampled_peak_alone_is_not_a_bound():
    # Code review case: sampled peak 1, mostly K=1, but the client's concurrency is not known.
    # A 0.1 s sample can miss a spike, so this must not be FAILED.
    r = ck.check_k_tiers("k", [drafts([1] * 20)], [drafts([1] * 30)], 3, 1, 9, (1, 0.0), (16, 1.0))[0]
    assert r.status == ck.NOT_EXERCISED and "lead" in r.detail


def test_another_client_on_the_server_voids_the_light_phase():
    r = ck.check_k_tiers("k", [drafts([1] * 20)], [drafts([1] * 30)], 3, 1, 9, (3, 0.0), (16, 1.0),
                         light_concurrency=1)[0]
    assert r.status == ck.NOT_EXERCISED and "another client" in r.detail


def test_min_tokens_short_answer_ending_by_length_fails():
    # Code review case: min_tokens 10, max_tokens 40, 3 tokens, finish_reason 'length'.
    r = ck.check_min_tokens("c", {"min_tokens": 10, "max_tokens": 40},
                            resp_with([5, 6, 7], "length"), {1}, baseline_len=2)
    assert r[0].status == ck.FAILED


def test_missing_candidates_become_not_exercised_cases():
    d = {"eos_ids": set(), "stop_token": None, "stop_string": None, "short_len": None, "source": {}}
    skipped = {c["case_id"]: c["not_exercised"] for c in plan.contract_cases("m", d) if "not_exercised" in c}
    assert set(skipped) == {"stop_token", "stop_string", "min_tokens"}


def test_missing_token_ids_is_flagged_as_a_harness_problem():
    r = ck.check_usage("c", {}, responses.Response(http_status=200, choices=[responses.Choice(index=0)],
                                                   usage={"completion_tokens": 0}))
    assert r[0].status == ck.FAILED and "harness problem" in r[0].detail


# ------------------------------------------------------------ the stream parser on its own
def test_stream_parser_reports_non_sse_lines_and_bad_json():
    body = "garbage\n\ndata: {not json}\n\ndata: [DONE]\n\n"
    errs = responses.from_sse(200, body, expect_usage=False).stream_errors
    assert any("not an SSE data line" in e for e in errs) and any("not JSON" in e for e in errs)


# ------------------------------------------------------------ Dynamic SD: only blame vLLM when the load crossed the switch
def k_tiers_result(res):
    return [r for r in res if r.contract == "k_tiers"][0]


def test_k_tiers_pass_needs_the_load_to_cross_and_k_to_change(tmp_path):
    r = k_tiers_result(run_against(tmp_path, k_tiers=(3, 1, 4)))
    assert r.status == ck.PASSED and "peak" in r.detail


def test_k_that_never_changes_under_heavy_load_is_a_lead(tmp_path):
    r = k_tiers_result(run_against(tmp_path, bugs={"never_switch_k"}, k_tiers=(3, 1, 4)))
    assert r.status == ck.NOT_EXERCISED and "lead" in r.detail


def test_k1_under_light_load_fails(tmp_path):
    r = k_tiers_result(run_against(tmp_path, bugs={"always_low_k"}, k_tiers=(3, 1, 4)))
    assert r.status == ck.FAILED


@pytest.mark.parametrize("bugs", [(), ("never_switch_k",)])
def test_load_below_the_switch_point_is_not_exercised_not_failed(tmp_path, bugs):
    r = k_tiers_result(run_against(tmp_path, bugs=bugs, k_tiers=(3, 1, 4), heavy=2))
    assert r.status == ck.NOT_EXERCISED and "never reached the switch point" in r.detail


# ------------------------------------------------------------ stop strings that span tokens or end inside one
PIECES = "Spell the pieces."


@pytest.fixture
def pieces_server():
    def start(bugs=()):
        srv = fake_server.FakeServer(bugs=bugs)
        servers.append(srv)
        return srv
    servers = []
    yield start
    for s in servers:
        s.close()


def pieces_text():
    return "".join(fake_server.word(t) for t in range(fake_server.PIECE_BASE, fake_server.PIECE_BASE + 40))


@pytest.mark.parametrize("keep", [False, True])
@pytest.mark.parametrize("stream", [False, True])
def test_stop_string_across_a_token_boundary_and_ending_inside_a_token(pieces_server, keep, stream):
    stop = "aajaa"  # 'aaj' + the first two letters of 'aak': spans a boundary, ends inside a token
    assert pieces_text().find(stop) == 27, "the stop string must first appear where the test expects"
    srv = pieces_server()
    req = plan.body("m", PIECES, stop=[stop], include_stop_str_in_output=keep, stream=stream)
    if stream:
        req["stream_options"] = {"include_usage": True}
    resp = run.post(srv.url, req)
    res = run.run_checks({"case_id": "pieces", "checks": ["stop_string", "usage"], "payload": req},
                         resp, {"max_k": 3, "eos_ids": {fake_server.EOS}})
    assert by_status(res, ck.FAILED) == []
    stop_res = [r for r in res if r.contract == "stop_string"][0]
    assert stop_res.status == ck.PASSED
    # the token that completes the stop string is kept, nothing after it
    assert resp.choices[0].token_ids[-1] == fake_server.PIECE_BASE + 10
    assert resp.choices[0].text == pieces_text()[:27 + (len(stop) if keep else 0)]


@pytest.mark.parametrize("bug", ["stop_string_left_in_text", "text_after_stop_string"])
def test_broken_stop_string_cut_is_caught_across_token_boundaries(pieces_server, bug):
    srv = pieces_server({bug})
    req = plan.body("m", PIECES, stop=["aajaa"], include_stop_str_in_output=False)
    res = run.run_checks({"case_id": "pieces", "checks": ["stop_string"], "payload": req},
                         run.post(srv.url, req), {"max_k": 3, "eos_ids": set()})
    assert [r for r in res if r.contract == "stop_string"][0].status == ck.FAILED


# ------------------------------------------------------------ synthetic failures are labelled as such in the report
def test_reports_from_the_fake_say_synthetic(tmp_path):
    import json
    res = run_against(tmp_path, bugs={"usage_off_by_one"})
    saved = json.load(open(tmp_path / "results.json"))
    assert saved["synthetic"] is True
    assert run.SYNTHETIC_BANNER in run.report("x", res, synthetic=True)
    assert run.SYNTHETIC_BANNER not in run.report("x", res, synthetic=False)


# ------------------------------------------------------------ install check: the pinned commit or stop
COMMIT = "b0632a4c08b7dd2018e7256c350c5fc8691fa624"


HASH = "ab" * 32


def test_install_check_picks_the_one_wheel_for_the_commit_and_keeps_its_hash():
    index = f"https://wheels.vllm.ai/{COMMIT}/vllm/"
    html = ('<a href="../../other/vllm-0.35.0-cp38-abi3-manylinux_2_28_x86_64.whl">a</a>'
            f'<a href="../../{COMMIT}/vllm-0.35.1.dev42%2Bgb0632a4c0-cp38-abi3-manylinux_2_28_x86_64.whl'
            f'#sha256={HASH}">b</a>'
            f'<a href="../../{COMMIT}/vllm-0.35.1.dev42%2Bgb0632a4c0-cp38-abi3-manylinux_2_28_aarch64.whl">c</a>')
    url, sha = install_check.wheel_from_index(html, COMMIT, index)
    assert url.startswith(f"https://wheels.vllm.ai/{COMMIT}/") and url.endswith("x86_64.whl")
    assert sha == HASH
    assert install_check.requirement_line(url, sha) == f"vllm @ {url} --hash=sha256:{HASH}"


def test_install_check_refuses_when_the_commit_has_no_wheel():
    with pytest.raises(SystemExit):
        install_check.wheel_from_index("<a href='x.whl'>x</a>", COMMIT, "https://w/")


def test_install_check_refuses_a_wheel_without_a_published_hash():
    with pytest.raises(SystemExit):
        install_check.requirement_line("https://wheels.vllm.ai/x/vllm.whl", None)


GOOD = dict(version="0.35.1.dev42+gb0632a4c0", module_version="0.35.1.dev42+gb0632a4c0",
            direct_url={"url": f"https://wheels.vllm.ai/{COMMIT}/vllm-0.35.1.whl"},
            torch_cuda="13.2", gpu_ok=True)


def test_install_check_accepts_the_pinned_build():
    assert install_check.problems(COMMIT, **GOOD) == []


@pytest.mark.parametrize(("change", "words"), [
    ({"version": "0.35.0", "module_version": "0.35.0"}, "does not carry"),
    ({"module_version": "0.34.0"}, "differs from the package metadata"),
    ({"direct_url": None}, "not installed from this commit"),
    ({"torch_cuda": "12.9"}, "CUDA"),
    ({"gpu_ok": False}, "does not see a GPU"),
])
def test_install_check_flags_every_kind_of_wrong_install(change, words):
    assert any(words in p for p in install_check.problems(COMMIT, **{**GOOD, **change}))


# ------------------------------------------------------------ exit status: a failed run must not look successful
@pytest.mark.parametrize(("bugs", "code"), [
    ((), 0),
    (("usage_off_by_one",), 1),
    (("metrics_missing_on_stop_string",), 0),  # known upstream issue #70291: reported, not a new failure
])
def test_exit_status_is_1_only_for_new_failures(tmp_path, bugs, code):
    srv = fake_server.FakeServer(bugs=bugs)
    try:
        got = run.main(["--base-url", srv.url, "--model", "fake", "--server", "x", "--max-k", "3",
                        "--out", str(tmp_path)])
    finally:
        srv.close()
    assert got == code


# ------------------------------------------------------------ pin-wheel: our own hash when the index has none
def test_pin_wheel_hashes_its_own_download_when_the_index_has_no_hash(tmp_path):
    import hashlib
    import json
    index = f"https://wheels.vllm.ai/{COMMIT}/vllm/"
    # the real index format, as served for b0632a4 on 14 Dec 2026: no #sha256 fragment
    html = (f'<a href="../../{COMMIT}/vllm-0.35.0rc1.dev886%2Bgb0632a4c0-cp311-abi3-manylinux_2_28_x86_64.whl">'
            'x</a><br/>')
    payload = b"pretend wheel bytes"
    line = install_check.pin_wheel(html, COMMIT, index, str(tmp_path), fetch=lambda url: payload)
    sha = hashlib.sha256(payload).hexdigest()
    assert line.endswith(f"--hash=sha256:{sha}") and "x86_64.whl" in line
    record = json.load(open(tmp_path / "wheel_provenance.json"))
    assert record["sha256"] == sha and "index publishes no hash" in record["source"]


def test_pin_wheel_uses_the_published_hash_when_there_is_one(tmp_path):
    index = f"https://wheels.vllm.ai/{COMMIT}/vllm/"
    html = f'<a href="../../{COMMIT}/vllm-0.35.1.dev42%2Bgb0632a4c0-cp38-abi3-manylinux_2_28_x86_64.whl#sha256={HASH}">x</a>'
    line = install_check.pin_wheel(html, COMMIT, index, str(tmp_path),
                                   fetch=lambda url: (_ for _ in ()).throw(AssertionError("must not download")))
    assert line.endswith(f"--hash=sha256:{HASH}")
