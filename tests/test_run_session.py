"""Runs scripts/run_session.py against a stand-in vllm and nvidia-smi. CPU only.

The stand-in server prints a few lines and waits to be stopped. The stand-in benchmark
writes a result file shaped like vllm bench serve's, from the arguments it was given.
A small local web server answers /health and /metrics. None of this shows that real
vLLM behaves the same way. It shows that the runner starts the planned servers, runs
exactly the planned commands in order, keeps every file, and stops when it should.
"""
import http.server
import json
import os
import pathlib
import signal
import socket
import subprocess
import sys
import tarfile
import threading
import time

import pytest

import bench_plan as bp
import make_prompt_files as mpf
import run_session as rs
from test_make_prompt_files import fake_dataset

ROOT = pathlib.Path(__file__).resolve().parent.parent

FAKE_VLLM = r'''#!%(python)s
import json, os, sys, time
work = os.environ["WORK"]
args = sys.argv[1:]

def arg(flag):
    return args[args.index(flag) + 1] if flag in args else None

if args[0] == "serve":
    print("(APIServer) INFO fake vllm serve", " ".join(args[1:]), flush=True)
    if os.environ.get("FAKE_SERVE_DIE"):
        sys.exit(1)
    while True:
        time.sleep(1)

name = arg("--result-filename")[:-5]
with open(os.path.join(work, "fake_calls.jsonl"), "a") as f:
    f.write(json.dumps(["vllm"] + args) + "\n")
time.sleep(float(os.environ.get("FAKE_SLEEP", "0")))
if name in os.environ.get("FAKE_EXIT", "").split(","):
    sys.exit(1)
server = open(os.path.join(work, "logs", "server.name")).read().strip()
arm = next(a for a in ("dynamic", "off", "k1", "k3") if a in server.split("_"))
n = int(arg("--num-prompts"))
conc = arg("--max-concurrency")
if conc:
    c = int(conc)
    base = 30 + 0.2 * c
    tpot = {"off": base * 1.2, "k1": base, "k3": base * (0.8 if c <= 16 else 1.1)}[arm]
    throughput = 6.0
else:
    tpot = {"off": 40.0, "k1": 34.0, "k3": 30.0, "dynamic": 28.0}[arm]
    throughput = float(arg("--request-rate")) * 0.99
tpot = json.loads(os.environ.get("FAKE_TPOT", "{}")).get(name, tpot)
failed = int(os.environ.get("FAKE_FAIL_COUNT", "1")) if name in os.environ.get("FAKE_FAIL", "").split(",") else 0
rate = arg("--request-rate")
result = {"num_prompts": n, "completed": n - failed, "failed": failed, "duration": 100.0,
          "errors": ["Timeout"] * failed + [""] * (n - failed), "output_lens": [0] * failed + [100] * (n - failed),
          "max_concurrency": int(conc) if conc else None, "request_rate": rate if rate == "inf" else float(rate),
          "request_throughput": throughput, "request_goodput": throughput * 0.9,
          "median_tpot_ms": tpot, "median_ttft_ms": 200.0, "p90_tpot_ms": tpot * 1.2, "p90_ttft_ms": 300.0,
          "median_e2el_ms": 4000.0}
os.makedirs(arg("--result-dir"), exist_ok=True)
with open(os.path.join(arg("--result-dir"), arg("--result-filename")), "w") as f:
    json.dump(result, f)
'''


class Fake(http.server.BaseHTTPRequestHandler):
    work = None

    def do_GET(self):
        if self.path == "/health":
            if os.path.exists(os.path.join(self.work, "fake_down")):
                self.send_error(503)
                return
            body = b"ok"
        elif self.path == "/metrics":
            body = ("vllm:spec_decode_num_drafts_total 10\nvllm:spec_decode_num_draft_tokens_total 20\n"
                    "vllm:spec_decode_num_accepted_tokens_total 5\nvllm:num_requests_running 3\n"
                    "vllm:num_requests_waiting 0\n").encode()
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_):
        pass


def make_pod(tmp_path, monkeypatch, name="work"):
    """A fresh fake pod: WORK folder, prompts dataset, stand-in binaries, web server."""
    work = tmp_path / name
    (work / "data").mkdir(parents=True)
    dataset, digest = fake_dataset(work / "data")
    checksums = mpf.make_files(dataset, str(tmp_path / f"{name}_ref"), expected_sha256=digest)
    manifest = tmp_path / f"{name}_manifest"
    manifest.write_text(mpf.manifest_text(checksums))
    fakebin = tmp_path / "fakebin"
    fakebin.mkdir(exist_ok=True)
    (fakebin / "vllm").write_text(FAKE_VLLM % {"python": sys.executable})
    (fakebin / "nvidia-smi").write_text("#!/bin/bash\necho 0\n")
    for tool in ("vllm", "nvidia-smi"):
        (fakebin / tool).chmod(0o755)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    handler = type("Handler", (Fake,), {"work": str(work)})
    server = http.server.ThreadingHTTPServer(("127.0.0.1", port), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    env = {"WORK": str(work), "PATH": f"{fakebin}:{os.environ['PATH']}", "LAB_PORT": str(port),
           "LAB_ALLOW_DIRTY": "1", "START_TIMEOUT": "30"}
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(mpf, "DATASET_SHA256", digest)
    monkeypatch.setattr(rs, "PROMPT_MANIFEST", str(manifest))
    monkeypatch.setattr(rs, "MIN_FREE_GB", 0)          # the test machine's disk is small
    return work, env, server


def running(pid):
    """True if the process exists and is not a finished (zombie) process waiting to be reaped."""
    if os.path.isdir("/proc"):
        try:
            with open(f"/proc/{pid}/stat") as f:
                return f.read().split(")")[-1].split()[0] != "Z"
        except FileNotFoundError:
            return False
    try:                            # no /proc (macOS): a signal check
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def calls(work):
    path = work / "fake_calls.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def planned(blocks):
    return [run.args for block in blocks for run in block.runs]


def commit_session_a(tmp_path, work):
    """What happens on the Mac after Session A: unpack the archive into a git repo and commit it."""
    (archive,) = list(work.glob("session_A_*.tgz"))
    repo = tmp_path / "repo"
    frozen = repo / "evidence" / "session-a"
    frozen.mkdir(parents=True)
    with tarfile.open(archive) as tar:
        tar.extractall(frozen)
    git = ["git", "-C", str(repo), "-c", "user.email=t@t", "-c", "user.name=t"]
    subprocess.run(git[:3] + ["init", "-q"], check=True)
    subprocess.run(git + ["add", "."], check=True)
    subprocess.run(git + ["commit", "-qm", "session a"], check=True)
    return frozen, git


# ---------------------------------------------------------------- the whole of Session A, then B
def test_session_a_then_b(tmp_path, monkeypatch):
    work, _, _ = make_pod(tmp_path, monkeypatch)
    assert rs.main(["session", "a"]) == 0

    decisions = work / "decisions"
    assert json.loads((decisions / "table.json").read_text())["table"] == [[1, 22, 3], [23, 64, 1]]
    assert json.loads((decisions / "static_k.json").read_text())["chosen_arm"] == "k3"
    assert json.loads((decisions / "capacity_profile.json").read_text())["rates"] == bp.rates(6.0)
    verdicts = json.loads((decisions / "verdicts_profile.json").read_text())
    assert {c["status"] for c in verdicts["conditions"]} == {"HELPS"} and verdicts["in_sample"]

    # Exactly the planned commands, in the planned order.
    p = rs.paths()
    table = [[1, 22, 3], [23, 64, 1]]
    expected = planned(bp.capacity_plan("profile", p["data_dir"], p["results"]))
    expected += planned(bp.sweep_plan(p["data_dir"], p["results"]))
    expected += planned(bp.measured_plan("profile", 6.0, table, data_dir=p["data_dir"], results_dir=p["results"]))
    assert calls(work) == expected

    # Every server started with the shared controls; only the speculation differs.
    serves = [line for line in (work / "logs" / "commands.log").read_text().splitlines() if " serve Qwen" in line]
    assert len(serves) == 1 + 2 + 12
    assert all("--disable-prefix-caching" in s and "--max-num-batched-tokens 2048" in s for s in serves)
    assert all("VLLM_HTTP_TIMEOUT_KEEP_ALIVE=75" in s for s in serves)

    # The archive holds the checksum list and every file it names.
    (archive,) = list(work.glob("session_A_*.tgz"))
    with tarfile.open(archive) as tar:
        names = set(tar.getnames())
    sums = [line.split()[1] for line in (work / "SHA256SUMS").read_text().splitlines()]
    assert "decisions/table.json" in sums and set(sums) <= names

    # Session B on a fresh pod, using the committed Session A evidence.
    frozen, _ = commit_session_a(tmp_path, work)
    work_b, _, _ = make_pod(tmp_path, monkeypatch, name="work_b")
    monkeypatch.setenv("LAB_FROZEN", str(frozen))
    assert rs.main(["session", "b"]) == 0
    final = json.loads((work_b / "decisions" / "verdicts_heldout_final.json").read_text())
    assert final["complete"] and final["references"] == {"off": "off", "best_static": "k3"}
    assert final["table"] == table
    assert not (work_b / "decisions" / "table.json").exists()       # B never builds a table
    assert not (work_b / "decisions" / "static_k.json").exists()    # nor picks a K
    assert list(work_b.glob("session_B_*.tgz"))


# ---------------------------------------------------------------- Session B's frozen inputs
@pytest.fixture
def after_session_a(tmp_path, monkeypatch):
    work, _, _ = make_pod(tmp_path, monkeypatch)
    for step in (["capacity", "profile"], ["sweep"], ["table"], ["measured", "profile"], ["static-k"],
                 ["pack", "A"]):
        assert rs.main(step) == 0
    frozen, git = commit_session_a(tmp_path, work)
    monkeypatch.setenv("LAB_FROZEN", str(frozen))
    return work, frozen, git


def test_session_b_accepts_the_committed_decisions(after_session_a):
    table, best = rs.frozen_decisions()
    assert table == [[1, 22, 3], [23, 64, 1]] and best == "k3"


def test_session_b_refuses_a_changed_table(after_session_a):
    _, frozen, _ = after_session_a
    path = frozen / "decisions" / "table.json"
    path.write_text(path.read_text().replace("22", "21"))
    with pytest.raises(rs.StepError, match="do not match their checksums"):
        rs.frozen_decisions()


def test_session_b_refuses_decisions_that_are_not_committed(after_session_a):
    _, frozen, _ = after_session_a
    # Change the table and its checksum together, but do not commit.
    path = frozen / "decisions" / "table.json"
    record = json.loads(path.read_text())
    record["table"] = [[1, 64, 1]]
    path.write_text(json.dumps(record))
    sums = frozen / "SHA256SUMS"
    lines = [f"{rs.sha256_file(path)}  decisions/table.json" if line.endswith("decisions/table.json") else line
             for line in sums.read_text().splitlines()]
    sums.write_text("\n".join(lines) + "\n")
    with pytest.raises(rs.StepError, match="not committed"):
        rs.frozen_decisions()


def test_session_b_refuses_without_session_a_evidence(tmp_path, monkeypatch):
    make_pod(tmp_path, monkeypatch)
    monkeypatch.setenv("LAB_FROZEN", str(tmp_path / "nowhere"))
    assert rs.main(["preflight", "b"]) == 1


# ---------------------------------------------------------------- escalation
def test_escalation_runs_only_the_listed_condition(after_session_a, tmp_path, monkeypatch):
    work_b, _, _ = make_pod(tmp_path, monkeypatch, name="work_b")
    # Dynamic SD slower than K=3 on seed 1 at moderate only: a straddle against K=3.
    monkeypatch.setenv("FAKE_TPOT", json.dumps({"heldout_measured_dynamic_s1_moderate": 33.5}))
    for step in (["capacity", "heldout"], ["measured", "heldout"], ["verdicts", "heldout"]):
        assert rs.main(step) == 0
    needed = json.loads((work_b / "decisions" / "verdicts_heldout_3seed.json").read_text())["escalation_needed"]
    assert needed == [{"level": "moderate", "references": ["k3"]}]
    before = len(calls(work_b))
    assert rs.main(["verdicts", "heldout-final"]) == 1          # refuses until escalation has run
    assert rs.main(["escalate"]) == 0
    extra = calls(work_b)[before:]
    assert len(extra) == 4
    assert all("--request-rate" in a and a[a.index("--request-rate") + 1] == bp.rates(6.0)["moderate"] for a in extra)
    assert rs.main(["verdicts", "heldout-final"]) == 0
    final = json.loads((work_b / "decisions" / "verdicts_heldout_final.json").read_text())
    cond = next(c for c in final["conditions"] if c["level"] == "moderate" and c["reference_arm"] == "k3")
    assert cond["escalated"] and cond["seeds"] == [0, 1, 2, 3, 4]


# ---------------------------------------------------------------- stopping and resuming
def test_a_failed_benchmark_stops_and_a_rerun_neither_reruns_nor_overwrites(tmp_path, monkeypatch):
    work, _, _ = make_pod(tmp_path, monkeypatch)
    assert rs.main(["capacity", "profile"]) == 0
    monkeypatch.setenv("FAKE_EXIT", "profile_sweep_k1_c004_s0")
    assert rs.main(["sweep"]) == 1
    assert not (work / "logs" / "server.pid").exists()            # the server was stopped
    kept = work / "results" / "controlled" / "profile" / "profile_sweep_k1_c001_s0.json"
    before = kept.read_bytes()
    n_calls = len(calls(work))

    monkeypatch.delenv("FAKE_EXIT")
    assert rs.main(["sweep"]) == 1                                # partly done block: stop, do nothing
    assert len(calls(work)) == n_calls
    assert kept.read_bytes() == before
    assert "only partly done" in (work / "logs" / "session.log").read_text()


def test_complete_blocks_are_skipped(tmp_path, monkeypatch):
    work, _, _ = make_pod(tmp_path, monkeypatch)
    assert rs.main(["capacity", "profile"]) == 0
    assert rs.main(["sweep"]) == 0
    n_calls = len(calls(work))
    assert rs.main(["sweep"]) == 0
    assert len(calls(work)) == n_calls
    assert "Skipping" in (work / "logs" / "session.log").read_text()


def test_an_invalid_saved_result_stops_instead_of_being_replaced(tmp_path, monkeypatch):
    work, _, _ = make_pod(tmp_path, monkeypatch)
    assert rs.main(["capacity", "profile"]) == 0
    assert rs.main(["sweep"]) == 0
    bad = work / "results" / "controlled" / "profile" / "profile_sweep_k3_c064_s0.json"
    bad.write_text("{}")
    assert rs.main(["sweep"]) == 1
    assert bad.read_text() == "{}"


def test_one_failed_request_is_kept_two_stop_the_step(tmp_path, monkeypatch):
    work, _, _ = make_pod(tmp_path, monkeypatch)
    for step in (["capacity", "profile"], ["sweep"], ["table"]):
        assert rs.main(step) == 0
    monkeypatch.setenv("FAKE_FAIL", "profile_measured_k1_s0_moderate")
    assert rs.main(["measured", "profile"]) == 0
    assert "WARNING: profile_measured_k1_s0_moderate has 1 failed" in (work / "logs" / "session.log").read_text()


def test_repeated_failed_requests_stop_the_step(tmp_path, monkeypatch):
    work, _, _ = make_pod(tmp_path, monkeypatch)
    for step in (["capacity", "profile"], ["sweep"], ["table"]):
        assert rs.main(step) == 0
    monkeypatch.setenv("FAKE_FAIL", "profile_measured_off_s0_light,profile_measured_off_s0_moderate")
    assert rs.main(["measured", "profile"]) == 1
    assert "2 runs in this step had failed requests" in (work / "logs" / "session.log").read_text()
    assert not (work / "results" / "controlled" / "profile" / "profile_measured_off_s0_heavy.json").exists()


def test_a_failed_capacity_run_stops(tmp_path, monkeypatch):
    work, _, _ = make_pod(tmp_path, monkeypatch)
    monkeypatch.setenv("FAKE_FAIL", "profile_capacity_off_c064_s0")
    assert rs.main(["capacity", "profile"]) == 1
    assert not (work / "decisions" / "capacity_profile.json").exists()


def test_a_server_that_does_not_start_stops_the_step(tmp_path, monkeypatch):
    work, _, _ = make_pod(tmp_path, monkeypatch)
    (work / "fake_down").write_text("")
    monkeypatch.setenv("FAKE_SERVE_DIE", "1")
    assert rs.main(["capacity", "profile"]) == 1
    assert calls(work) == []


def test_decisions_are_never_replaced(tmp_path, monkeypatch):
    work, _, _ = make_pod(tmp_path, monkeypatch)
    for step in (["capacity", "profile"], ["sweep"], ["table"]):
        assert rs.main(step) == 0
    table = work / "decisions" / "table.json"
    before = table.read_bytes()
    assert rs.main(["table"]) == 0
    assert table.read_bytes() == before
    assert "already exists, keeping it" in (work / "logs" / "session.log").read_text()


def test_preflight_refuses_prompt_files_that_do_not_match(tmp_path, monkeypatch):
    make_pod(tmp_path, monkeypatch)
    bad = tmp_path / "bad_manifest"
    bad.write_text("0" * 64 + "  profile_seed0.jsonl\n")
    monkeypatch.setattr(rs, "PROMPT_MANIFEST", str(bad))
    assert rs.main(["preflight", "a"]) == 1


def test_preflight_passes_on_a_clean_fake_pod(tmp_path, monkeypatch):
    work, _, _ = make_pod(tmp_path, monkeypatch)
    assert rs.main(["preflight", "a"]) == 0
    assert len(list((work / "data" / "workloads").glob("*.jsonl"))) == 10


def test_unknown_steps_and_arguments_are_refused(tmp_path, monkeypatch):
    monkeypatch.setenv("WORK", str(tmp_path))
    assert rs.main([]) == 1
    assert rs.main(["session", "c"]) == 1
    assert rs.main(["measured", "everything"]) == 1


# ---------------------------------------------------------------- interruption
def test_an_interrupt_stops_the_server_and_keeps_every_file(tmp_path, monkeypatch):
    work, env, _ = make_pod(tmp_path, monkeypatch)
    for step in (["capacity", "profile"], ["sweep"], ["table"]):
        assert rs.main(step) == 0
    full_env = dict(os.environ, **env, FAKE_SLEEP="60", PYTHONPATH=str(ROOT / "scripts"))
    # The stand-in prompts and manifest need the patched checksum, which a new process does
    # not have, so this runs a measured step (no preflight) in a separate process.
    proc = subprocess.Popen([sys.executable, str(ROOT / "scripts" / "run_session.py"), "measured", "profile"],
                            env=full_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    deadline = time.time() + 60
    while len(calls(work)) < 16 and time.time() < deadline:     # 15 calls so far, then the first measured run
        time.sleep(0.2)
    pid = int((work / "logs" / "server.pid").read_text())
    proc.send_signal(signal.SIGINT)
    out, _ = proc.communicate(timeout=60)
    assert proc.returncode == 130, out
    assert "interrupted" in out
    assert not (work / "logs" / "server.pid").exists()
    assert not running(pid)
    assert not (work / "results" / "controlled" / "profile" / "profile_measured_off_s0_light.json").exists()
    assert (work / "results" / "controlled" / "profile" / "profile_sweep_k3_c064_s0.json").exists()
    assert (work / "logs" / "running_profile_measured_off_s0_light.csv").exists()   # the sampler was stopped
