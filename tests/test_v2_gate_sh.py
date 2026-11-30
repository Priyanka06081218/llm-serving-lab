"""Runs scripts/v2_gate.sh from start to finish against a stand-in `vllm`. CPU only.

The stand-in prints V2-style startup lines, answers /health and /metrics from a small
local web server, and writes benchmark result files. It shows that the script starts
the right servers, saves the evidence in the right places and stops on a bad result.
It does not show that real vLLM prints these lines. That is what the A40 gate is for.
"""
import http.server
import json
import os
import pathlib
import socket
import subprocess
import sys
import threading

import pytest

import gate_fixtures as fx

ROOT = pathlib.Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "v2_gate.sh"
TESTS = pathlib.Path(__file__).resolve().parent

FAKE_VLLM = '''#!%(python)s
import json, os, sys
sys.path.insert(0, %(tests)r)
import gate_fixtures as fx

work = os.environ["WORK"]
args = sys.argv[1:]
opts = json.loads(os.environ.get("FAKE_LOG_OPTS", "{}"))


def arg(flag):
    return args[args.index(flag) + 1] if flag in args else None


if args[0] == "serve":
    spec = arg("--speculative-config")
    arm = "off"
    if spec:
        arm = "dynamic" if "per_batch_size" in spec else ("k1" if '"num_speculative_tokens":1' in spec else "k3")
    print(fx.server_log(arm, **opts.get(arm, {})), flush=True)
    import time
    time.sleep(120)
elif args[:2] == ["bench", "serve"]:
    arm = open(os.path.join(work, "logs", "server.name")).read().strip().replace("gate_", "")
    conc, n = int(arg("--max-concurrency")), int(arg("--num-prompts"))
    out = os.path.join(arg("--result-dir"), arg("--result-filename"))
    json.dump(fx.result_json(n), open(out, "w"))
    c = fx.counters(arm, conc)
    page = os.path.join(work, "fake_metrics.prom")
    totals = {"drafts": 0.0, "draft_tokens": 0.0, "accepted_tokens": 0.0}
    if os.path.exists(page):
        for line in open(page):
            key, value = line.split()
            totals[key] = float(value)
    if c:
        for key in totals:
            totals[key] += c[key]
    with open(page, "w") as f:
        for key, value in totals.items():
            f.write(f"{key} {value}\\n")
    print("Successful requests:", n)
'''


class Metrics(http.server.BaseHTTPRequestHandler):
    page = None

    def do_GET(self):
        if self.path == "/health":
            body = b"ok"
        elif self.path == "/metrics":
            totals = {}
            if os.path.exists(self.page):
                totals = dict(line.split() for line in open(self.page))
            body = "".join(f'{name}{{engine="0"}} {totals.get(key, 0.0)}\n' for name, key in (
                ("vllm:spec_decode_num_drafts_total", "drafts"),
                ("vllm:spec_decode_num_draft_tokens_total", "draft_tokens"),
                ("vllm:spec_decode_num_accepted_tokens_total", "accepted_tokens"),
                ("vllm:prefix_cache_queries_total", "queries"))).encode()
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_):
        pass


@pytest.fixture
def fake_pod(tmp_path):
    work = tmp_path / "work"
    (work / "vllm-env" / "bin").mkdir(parents=True)
    (work / "vllm-env" / "bin" / "activate").write_text("")
    (work / "data").mkdir()
    (work / "data" / "question.jsonl").write_text('{"category": "qa"}\n')
    fakebin = tmp_path / "fakebin"
    fakebin.mkdir()
    (fakebin / "vllm").write_text(FAKE_VLLM % {"python": sys.executable, "tests": str(TESTS)})
    (fakebin / "nvidia-smi").write_text("#!/bin/bash\necho 0\n")
    for name in ("vllm", "nvidia-smi"):
        (fakebin / name).chmod(0o755)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    handler = type("Handler", (Metrics,), {"page": str(work / "fake_metrics.prom")})
    server = http.server.ThreadingHTTPServer(("127.0.0.1", port), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield work, fakebin, port
    server.shutdown()


def run_gate(fake_pod, step, log_opts=None):
    work, fakebin, port = fake_pod
    env = {"WORK": str(work), "PATH": f"{fakebin}:/usr/bin:/bin", "LAB_PORT": str(port),
           "PYTHON": sys.executable, "FAKE_LOG_OPTS": json.dumps(log_opts or {}), "START_TIMEOUT": "30"}
    return subprocess.run(["bash", str(SCRIPT), step], capture_output=True, text=True, env=env, timeout=120)


def test_all_four_arms_run_and_the_gate_passes(fake_pod):
    work = fake_pod[0]
    done = run_gate(fake_pod, "all")
    assert done.returncode == 0, done.stdout + done.stderr
    assert "Result: PASS" in done.stdout
    logs, results = work / "logs", work / "results" / "v2gate"
    for arm in fx.ARMS:
        assert (logs / f"server_gate_{arm}.log").exists()
        assert (logs / f"gate_nvidia_{arm}_up.txt").exists()
        assert (logs / f"gate_metrics_{arm}.txt").exists()
    assert sorted(p.name for p in results.glob("*.json")) == [
        "gate_dynamic_c04.json", "gate_dynamic_c32.json", "gate_k1_c08.json", "gate_k3_c08.json", "gate_off_c08.json"]
    # Nothing leaked into the session 1 results folder.
    assert not list((work / "results" / "validate").glob("*.json"))


def test_every_server_command_has_the_shared_controls_and_only_the_speculation_differs(fake_pod):
    work = fake_pod[0]
    assert run_gate(fake_pod, "all").returncode == 0
    serves = [line.split("] ", 1)[1] for line in (work / "logs" / "commands.log").read_text().splitlines() if " serve Qwen" in line]
    assert len(serves) == 4
    for command in serves:
        assert "VLLM_USE_V2_MODEL_RUNNER=1" in command
        assert "--disable-prefix-caching" in command
        assert "--max-num-batched-tokens 2048" in command
    bases = {c.split("--speculative-config")[0].rstrip() for c in serves}
    assert len(bases) == 1
    assert sum("--speculative-config" in c for c in serves) == 3


def test_a_failing_arm_stops_the_run_and_keeps_the_evidence(fake_pod):
    work = fake_pod[0]
    done = run_gate(fake_pod, "all", log_opts={"k1": {"v2": False}})
    assert done.returncode == 1, done.stdout + done.stderr
    assert "[FAIL] 1." in done.stdout
    assert "Stopping after 'k1'" in done.stdout
    assert "Nothing was switched" in done.stdout
    logs = work / "logs"
    assert (logs / "server_gate_k1.log").exists()
    assert not (logs / "server_gate_k3.log").exists()      # the run stopped before K=3
    assert "VLLM_USE_V2_MODEL_RUNNER=0" not in (logs / "commands.log").read_text()


def test_a_hold_also_stops_the_run(fake_pod):
    done = run_gate(fake_pod, "all", log_opts={"off": {"scheduled": 2048, "captures": ("PIECEWISE",)}})
    assert done.returncode == 2, done.stdout + done.stderr
    assert "[HOLD] 4." in done.stdout
    assert "Investigate the specific discrepancy" in done.stdout


def test_one_arm_at_a_time_then_the_report(fake_pod):
    first = run_gate(fake_pod, "off")
    assert first.returncode == 0, first.stdout + first.stderr
    assert "Arms not run yet: k1, k3, dynamic" in first.stdout
    assert run_gate(fake_pod, "dynamic").returncode == 0
    again = run_gate(fake_pod, "report")
    assert again.returncode == 0
    assert "Arms with a server log: off, dynamic" in again.stdout


def test_unknown_step_prints_the_usage(fake_pod):
    done = run_gate(fake_pod, "nonsense")
    assert done.returncode == 1
    assert "bash scripts/v2_gate.sh off" in done.stdout
