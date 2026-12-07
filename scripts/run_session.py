"""Run the controlled benchmark on the pod, one step at a time (docs/experiment-design.md, section 8).

It plans nothing itself. Commands and server order come from bench_plan.py (Piece 2), the
table and best static K from select_policy.py (Piece 3), verdicts from verdicts.py (Piece 4).
Servers start and stop through scripts/lib.sh, the same path the V2 gate used.

Session A (profile):  python scripts/run_session.py session a
  preflight a, capacity profile, sweep, table, measured profile, static-k, verdicts profile, pack A
Session B (held-out): python scripts/run_session.py session b
  preflight b, capacity heldout, measured heldout, verdicts heldout, escalate,
  verdicts heldout-final, pack B

Every step can also be run on its own, for example: python scripts/run_session.py sweep

Rules it keeps:
- A server block is skipped only if every one of its result files is there and valid.
  If some are there and some are not, or one is invalid, it stops and changes nothing:
  a replacement run needs a written reason (design, section 9).
- No result file and no decision file is ever overwritten.
- Session B uses the table and best static K committed from Session A
  (evidence/session-a/decisions/), checked against that folder's SHA256SUMS. It never
  builds a new table or picks a new K.
- On an error or Ctrl-C it stops the sampler and the server, keeps every file, packs
  what exists, and exits with a non-zero status.
- lib.sh refuses new runs after the session's 3-hour limit. That is a time limit, not a
  spending limit, and it does not stop the pod. The $5 budget is checked by hand in the
  RunPod console.

Run it from the repo folder with the vLLM environment active
(source /workspace/vllm-env/bin/activate).
"""
import datetime
import hashlib
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import tarfile
import urllib.request

import bench_plan as bp
import make_prompt_files as mpf
import select_policy as sp
import verdicts as vd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
LIB = os.path.join(HERE, "lib.sh")
METRICS = os.path.join(HERE, "metrics_tool.py")
PROMPT_MANIFEST = os.path.join(REPO, "configs", "prompt_files.sha256")
BENCH_TIMEOUT_S = 1800       # far longer than any planned run; a hang stops the step
MIN_FREE_GB = 20
REPEATED_FAILURES = 2        # this many runs with failed requests in one step: stop


class StepError(Exception):
    """Something is wrong. The step stops; nothing is overwritten."""


# ---------------------------------------------------------------- places
def paths():
    """Read every time, so tests can point WORK somewhere else."""
    work = os.environ.get("WORK", "/workspace")
    return {
        "work": work,
        "logs": os.path.join(work, "logs"),
        "results": os.path.join(work, "results", "controlled"),
        "data_dir": os.path.join(work, "data", "workloads"),
        "dataset": os.path.join(work, "data", "question.jsonl"),
        "decisions": os.path.join(work, "decisions"),
        "frozen": os.environ.get("LAB_FROZEN", os.path.join(REPO, "evidence", "session-a")),
    }


def say(message):
    print(message, flush=True)
    p = paths()
    os.makedirs(p["logs"], exist_ok=True)
    with open(os.path.join(p["logs"], "session.log"), "a") as f:
        f.write(message + "\n")


def sha256_file(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def read_json(path, what):
    try:
        with open(path) as f:
            return json.load(f)
    except FileNotFoundError:
        raise StepError(f"{what} is missing ({path}). Run the step that makes it first.") from None


def write_decision(name, record):
    """Save a decision record once. If it already exists it is kept, never replaced."""
    path = os.path.join(paths()["decisions"], name)
    if os.path.exists(path):
        say(f"{name} already exists, keeping it (sha256 {sha256_file(path)}).")
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    digest = sp.write_record(record, path)
    say(f"Saved {name} (sha256 {digest}).")
    return path


# ---------------------------------------------------------------- lib.sh and the server
def lib(function, *args):
    """Call one lib.sh function in bash. Returns its exit code; its output goes to the log."""
    done = subprocess.run(["bash", "-c", f'source "$0"; {function} "$@"', LIB, *args],
                          capture_output=True, text=True, stdin=subprocess.DEVNULL)
    for line in (done.stdout + done.stderr).splitlines():
        say(f"  {line}")
    return done.returncode


def server_alive():
    port = os.environ.get("LAB_PORT", str(bp.PORT))
    try:
        with urllib.request.urlopen(f"http://localhost:{port}/health", timeout=10):
            return True
    except OSError:
        return False


def out_of_memory(server):
    log = os.path.join(paths()["logs"], f"server_{server}.log")
    try:
        with open(log, errors="replace") as f:
            text = f.read()
    except FileNotFoundError:
        return False
    return "out of memory" in text.lower() or "OutOfMemoryError" in text


def log_command(args):
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    with open(os.path.join(paths()["logs"], "commands.log"), "a") as f:
        f.write(f"[{stamp}] {shlex.join(args)}\n")


# ---------------------------------------------------------------- checking saved results
def run_problems(run):
    """Problems that make a saved result unusable. Failed requests in a measured run are
    not a problem here: they are evidence, and the verdict step handles them."""
    if run.kind in ("capacity", "sweep"):
        return sp.check_result(run)[1]
    return vd.read_run(run)[1]


def block_state(block):
    """'todo' (no result yet), 'done' (every result there and valid), or raises StepError."""
    present = [r for r in block.runs if os.path.exists(r.result_file)]
    if not present:
        return "todo"
    problems = [p for r in present for p in run_problems(r)]
    missing = [r.name for r in block.runs if r not in present]
    if missing or problems:
        lines = [f"missing: {name}" for name in missing] + problems
        raise StepError(f"server block {block.server} is only partly done or has an invalid result. "
                        "Nothing was rerun or overwritten. Decide what to do and write the reason down:\n  "
                        + "\n  ".join(lines))
    return "done"


# ---------------------------------------------------------------- running
class Runner:
    def __init__(self):
        self.failed_runs = 0
        self.watcher = None
        self.stop_file = None

    def block(self, block):
        if block_state(block) == "done":
            say(f"Server block {block.server}: all {len(block.runs)} results are there and valid. Skipping.")
            return
        if lib("session_guard") != 0:
            raise StepError("the session time limit is used up. Nothing new was started.")
        say(f"Starting server {block.server} ({block.arm}).")
        try:
            # Inside the try, so an interrupt during start-up still stops the server.
            if lib("start_server", block.server, *block.server_args) != 0:
                raise StepError(f"server {block.server} did not start. See logs/server_{block.server}.log.")
            for run in block.runs:
                self.run(run, block.server)
        finally:
            self.stop_watcher()
            say(f"Stopping server {block.server}.")
            lib("stop_server")

    def run(self, run, server):
        p = paths()
        if os.path.exists(run.result_file):
            raise StepError(f"{run.result_file} already exists. It is never overwritten.")
        if lib("session_guard") != 0:
            raise StepError("the session time limit is used up. Nothing new was started.")
        os.makedirs(os.path.dirname(run.result_file), exist_ok=True)
        snap = os.path.join(p["logs"], f"snap_{run.name}")
        if run.arm != "off":
            self.metrics("snap", snap + "_before.json")
        self.stop_file = os.path.join(p["logs"], f"{run.name}.done")
        self.watcher = subprocess.Popen(
            [sys.executable, METRICS, "watch", "--stop-file", self.stop_file,
             "--out", os.path.join(p["logs"], f"running_{run.name}.csv"), "--max-seconds", "3600"],
            stdout=open(os.path.join(p["logs"], f"watch_{run.name}.log"), "w"),
            stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        log_command(run.args)
        say(f"Run {run.name} ({run.condition}, seed {run.seed}).")
        try:
            with open(os.path.join(p["logs"], f"bench_{run.name}.log"), "w") as out:
                code = subprocess.run(run.args, stdout=out, stderr=subprocess.STDOUT,
                                      stdin=subprocess.DEVNULL, timeout=BENCH_TIMEOUT_S).returncode
        except subprocess.TimeoutExpired:
            raise StepError(f"{run.name} took longer than {BENCH_TIMEOUT_S} s and was stopped.") from None
        finally:
            self.stop_watcher()
        if code != 0:
            raise StepError(f"the benchmark {run.name} exited with code {code}. See logs/bench_{run.name}.log.")
        if run.arm != "off":
            self.metrics("snap", snap + "_after.json")
            self.metrics("delta", snap + "_before.json", snap + "_after.json", "--label", run.name)
        self.after_run(run, server)

    def after_run(self, run, server):
        problems = run_problems(run)
        if problems:
            raise StepError("the result is not usable:\n  " + "\n  ".join(problems))
        with open(run.result_file) as f:
            failed = json.load(f).get("failed", 0)
        if failed:
            self.failed_runs += 1
            say(f"WARNING: {run.name} has {failed} failed requests. Kept as evidence; "
                "its conditions will be NOT JUDGED — FAILED REQUESTS.")
            if self.failed_runs >= REPEATED_FAILURES:
                raise StepError(f"{self.failed_runs} runs in this step had failed requests. "
                                "Stopping to find the cause before spending more.")
        if out_of_memory(server):
            raise StepError(f"the log of server {server} reports out of memory. Stopping.")
        if not server_alive():
            raise StepError(f"server {server} stopped answering after {run.name}. Stopping.")

    def metrics(self, *args):
        done = subprocess.run([sys.executable, METRICS, *args], capture_output=True, text=True,
                              stdin=subprocess.DEVNULL)
        for line in (done.stdout + done.stderr).splitlines():
            say(f"  {line}")

    def stop_watcher(self):
        if self.watcher is None:
            return
        open(self.stop_file, "w").close()
        try:
            self.watcher.wait(timeout=30)
        except subprocess.TimeoutExpired:
            self.watcher.kill()
        self.watcher = None


# ---------------------------------------------------------------- what Session B may use
def frozen_decisions():
    """The table and best static K committed from Session A, after checking them."""
    frozen = paths()["frozen"]
    sums = os.path.join(frozen, "SHA256SUMS")
    if not os.path.exists(sums):
        raise StepError(f"{sums} is missing. Unpack and commit the Session A evidence first.")
    listed = {}
    with open(sums) as f:
        for line in f:
            if line.strip():
                digest, name = line.split(maxsplit=1)
                listed[name.strip()] = digest
    for name in ("decisions/table.json", "decisions/static_k.json"):
        if name not in listed:
            raise StepError(f"{name} is not in {sums}.")
    bad = [n for n, d in listed.items()
           if not os.path.exists(os.path.join(frozen, n)) or sha256_file(os.path.join(frozen, n)) != d]
    if bad:
        raise StepError("these Session A files do not match their checksums:\n  " + "\n  ".join(bad))
    for name in ("SHA256SUMS", "decisions/table.json", "decisions/static_k.json"):
        path = os.path.join(frozen, name)
        tracked = subprocess.run(["git", "-C", frozen, "ls-files", "--error-unmatch", name],
                                 capture_output=True).returncode == 0
        clean = subprocess.run(["git", "-C", frozen, "diff", "--quiet", "HEAD", "--", name],
                               capture_output=True).returncode == 0
        if not (tracked and clean):
            raise StepError(f"{path} is not committed as it is. Commit the Session A evidence first.")
    table = read_json(os.path.join(frozen, "decisions", "table.json"), "the Session A table")["table"]
    best = read_json(os.path.join(frozen, "decisions", "static_k.json"), "the Session A static K")["chosen_arm"]
    bp.check_table(table)
    if best not in bp.STATIC_K:
        raise StepError(f"the Session A static K record names {best!r}, not k1 or k3.")
    return table, best


def table_for(workload):
    if workload == "heldout":
        return frozen_decisions()[0]
    return read_json(os.path.join(paths()["decisions"], "table.json"), "table.json")["table"]


def best_arm_for(workload):
    if workload == "heldout":
        return frozen_decisions()[1]
    return read_json(os.path.join(paths()["decisions"], "static_k.json"), "static_k.json")["chosen_arm"]


def capacity_for(workload):
    return read_json(os.path.join(paths()["decisions"], f"capacity_{workload}.json"),
                     f"capacity_{workload}.json")["capacity"]


# ---------------------------------------------------------------- steps
def step_preflight(which):
    p = paths()
    say(f"Preflight for Session {which.upper()}.")
    head = subprocess.run(["git", "-C", REPO, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    say(f"Repo commit: {head or 'unknown'}")
    dirty = subprocess.run(["git", "-C", REPO, "status", "--porcelain", "--untracked-files=no"],
                           capture_output=True, text=True).stdout.strip()
    if dirty and os.environ.get("LAB_ALLOW_DIRTY") != "1":
        raise StepError("tracked files differ from the commit. The pod must run committed code:\n" + dirty)
    if shutil.which("vllm") is None:
        raise StepError("vllm is not on PATH. Run: source /workspace/vllm-env/bin/activate")
    used = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                          capture_output=True, text=True).stdout.strip().splitlines()
    if not used or int("".join(c for c in used[0] if c.isdigit()) or 0) >= 1000:
        raise StepError(f"the GPU is not idle (memory used: {used}). Stop whatever is running first.")
    free_gb = shutil.disk_usage(p["work"]).free / 1e9
    if free_gb < MIN_FREE_GB:
        raise StepError(f"only {free_gb:.0f} GB free on {p['work']}, need {MIN_FREE_GB}.")
    try:
        checksums = mpf.make_files(p["dataset"], p["data_dir"], expected_sha256=mpf.DATASET_SHA256)
    except (mpf.DesignError, OSError) as error:
        raise StepError(f"the prompt files could not be made: {error}") from None
    problems = mpf.compare(checksums, mpf.read_manifest(PROMPT_MANIFEST))
    if problems:
        raise StepError("the prompt files do not match configs/prompt_files.sha256:\n  " + "\n  ".join(problems))
    say(f"All {len(checksums)} prompt files match configs/prompt_files.sha256.")
    if which == "b":
        table, best = frozen_decisions()
        say(f"Session A decisions checked: table {json.dumps(table)}, best static {best}.")
    say("Budget: $5 for Sessions A and B together. Check the RunPod console now; no script enforces it.")
    lib("session_clock")


def step_capacity(workload):
    p = paths()
    blocks = bp.capacity_plan(workload, data_dir=p["data_dir"], results_dir=p["results"])
    Runner().block(blocks[0])
    run = blocks[0].runs[0]
    result, problems = sp.check_result(run)
    if problems:
        raise StepError("the capacity run is not usable:\n  " + "\n  ".join(problems))
    capacity = result["request_throughput"]
    write_decision(f"capacity_{workload}.json", {
        "step": "capacity", "workload": workload, "capacity": capacity, "rates": bp.rates(capacity),
        "result_file": run.result_file, "sha256": sha256_file(run.result_file)})


def step_sweep():
    p = paths()
    runner = Runner()
    for block in bp.sweep_plan(data_dir=p["data_dir"], results_dir=p["results"]):
        runner.block(block)


def step_table():
    p = paths()
    record = sp.build_table(results_dir=p["results"], data_dir=p["data_dir"])
    write_decision("table.json", record)
    if record["warning"]:
        say(f"WARNING: {record['warning']}")


def step_measured(workload):
    p = paths()
    runner = Runner()
    for block in bp.measured_plan(workload, capacity_for(workload), table_for(workload),
                                  data_dir=p["data_dir"], results_dir=p["results"]):
        runner.block(block)


def step_static_k():
    p = paths()
    record = sp.choose_static_k(capacity_for("profile"), table_for("profile"),
                                results_dir=p["results"], data_dir=p["data_dir"])
    write_decision("static_k.json", record)


def step_verdicts(which):
    p = paths()
    workload = "profile" if which == "profile" else "heldout"
    name = {"profile": "verdicts_profile.json", "heldout": "verdicts_heldout_3seed.json",
            "heldout-final": "verdicts_heldout_final.json"}[which]
    record = vd.judge(workload, capacity_for(workload), table_for(workload), best_arm_for(workload),
                      results_dir=p["results"], data_dir=p["data_dir"])
    if which == "heldout-final" and not record["complete"]:
        raise StepError("some conditions still need escalation runs. Run the escalate step first.")
    write_decision(name, record)
    for cond in record["conditions"]:
        label = " (escalated)" if cond["escalated"] else ""
        say(f"  {workload} {cond['level']:9} vs {cond['reference_arm']:4}: {cond['status']}{label}")


def step_escalate():
    p = paths()
    record = read_json(os.path.join(p["decisions"], "verdicts_heldout_3seed.json"), "the 3-seed held-out verdicts")
    needed = record["escalation_needed"]
    if not needed:
        say("No held-out condition needs escalation.")
        return
    table = table_for("heldout")
    runner = Runner()
    for item in needed:
        say(f"Escalating {item['level']} for {', '.join(item['references'])}: seeds 3 and 4.")
        for block in bp.escalation_plan(item["level"], item["references"], capacity_for("heldout"), table,
                                        data_dir=p["data_dir"], results_dir=p["results"]):
            runner.block(block)


def step_pack(label):
    """Write SHA256SUMS for everything kept, then one archive. Never replaces an archive."""
    p = paths()
    work = p["work"]
    files = []
    for folder in ("logs", os.path.join("results", "controlled"), "decisions"):
        for root, _, names in os.walk(os.path.join(work, folder)):
            files += [os.path.relpath(os.path.join(root, n), work) for n in names]
    files = sorted(f for f in files if not f.endswith((".pid", "server.name")))
    with open(os.path.join(work, "SHA256SUMS"), "w") as f:
        f.writelines(f"{sha256_file(os.path.join(work, name))}  {name}\n" for name in files)
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    archive = os.path.join(work, f"session_{label}_{stamp}.tgz")
    with tarfile.open(archive, "x:gz") as tar:
        for name in ["SHA256SUMS"] + files:
            tar.add(os.path.join(work, name), arcname=name)
    say(f"Packed {len(files)} files into {archive}")
    say(f"sha256 {sha256_file(archive)}  {os.path.basename(archive)}")
    say("Download it, check the checksum on the Mac, and only then stop the pod.")


SESSIONS = {
    "a": [("preflight", "a"), ("capacity", "profile"), ("sweep",), ("table",), ("measured", "profile"),
          ("static-k",), ("verdicts", "profile"), ("pack", "A")],
    "b": [("preflight", "b"), ("capacity", "heldout"), ("measured", "heldout"), ("verdicts", "heldout"),
          ("escalate",), ("verdicts", "heldout-final"), ("pack", "B")],
}

STEPS = {
    "preflight": (step_preflight, {"a", "b"}),
    "capacity": (step_capacity, {"profile", "heldout"}),
    "sweep": (step_sweep, None),
    "table": (step_table, None),
    "measured": (step_measured, {"profile", "heldout"}),
    "static-k": (step_static_k, None),
    "verdicts": (step_verdicts, {"profile", "heldout", "heldout-final"}),
    "escalate": (step_escalate, None),
    "pack": (step_pack, {"A", "B", "A-partial", "B-partial"}),
}


def do_step(name, *args):
    function, allowed = STEPS[name]
    if len(args) > 1 or (allowed is None) != (not args) or (allowed is not None and args[0] not in allowed):
        raise StepError(f"step {name} takes {sorted(allowed) if allowed else 'no argument'}")
    say(f"== {name} {' '.join(args)} ==")
    function(*args)


def _interrupt(signum, _frame):
    raise KeyboardInterrupt(f"signal {signum}")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    signal.signal(signal.SIGTERM, _interrupt)
    if not argv or (argv[0] not in STEPS and argv[0] != "session"):
        print(__doc__.split("Rules it keeps:")[0].strip())
        return 1
    session = argv[1] if argv[0] == "session" and len(argv) == 2 else None
    if argv[0] == "session" and session not in SESSIONS:
        print("Usage: python scripts/run_session.py session a|b")
        return 1
    steps = SESSIONS[session] if session else [tuple(argv)]
    try:
        for step in steps:
            do_step(*step)
    except (StepError, sp.SelectionError, bp.PlanError) as error:
        say(f"STOPPED: {error}")
        code = 1
    except KeyboardInterrupt:
        say("STOPPED: interrupted. The server and sampler were stopped and every file was kept.")
        code = 130
    else:
        say("Done.")
        return 0
    if session:
        try:
            step_pack(f"{session.upper()}-partial")
        except Exception as error:  # noqa: BLE001  packing is a courtesy here; report and go on
            say(f"Could not pack the partial evidence: {error}")
    return code


if __name__ == "__main__":
    sys.exit(main())
