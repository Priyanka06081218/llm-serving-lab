#!/usr/bin/env python3
"""Reads the evidence saved by scripts/v2_gate.sh and prints one verdict per check.

  gate_report.py                 use /workspace/logs and /workspace/results/v2gate
  gate_report.py --logs L --results R

Each check ends as PASS, HOLD, FAIL or NOT RUN.
  PASS     the evidence is there and matches.
  HOLD     something has to be understood before any speed number is read.
  FAIL     the arm or setting does not work as chosen.
  NOT RUN  the arm that would produce the evidence has not been run yet.

The log patterns come from the vLLM 0.33.0 source and from the session 1 logs
(docs/v2-gate-checklist.md lists where). None has been checked against a real
V2 log yet. If V2 prints something different, fix the pattern here.

Exit code: 0 all pass, 1 any FAIL, 2 any HOLD, 3 nothing wrong but not every arm has run.
"""
import argparse
import json
import os
import re
import shlex
import sys

import metrics_tool
import summarize_bench as sb

PASS, HOLD, FAIL, NOT_RUN = "PASS", "HOLD", "FAIL", "NOT RUN"
ARMS = ("off", "k1", "k3", "dynamic")
SPEC_TOKENS = {"k1": 1, "k3": 3, "dynamic": 3}
RUNS = {"off": ("c08",), "k1": ("c08",), "k3": ("c08",), "dynamic": ("c04", "c32")}
SAME_PROMPT_ARMS = ("off", "k1", "k3")
TOKEN_BUDGET = 2048
# KV cache sizes from session 1 (evidence/session1/logs). Session 1 had no K=1 server.
SESSION1_KV_TOKENS = {"off": 169568, "k3": 149104, "dynamic": 149232}
KV_DROP_LIMIT = 0.10      # proposed: a reason to look, not a reason to stop
DYN_C04_MIN = 2.90        # proposed: draft tokens per draft at concurrency 4
DYN_C32_CONFIRMED = 1.5   # F-003: written down before the session 1 run
DYN_C32_WRONG = 2.5       # same limits as metrics_tool.py delta --prediction
CAP_SPREAD_LIMIT = 10.0   # proposed: percentage points between same-prompt runs
CAP = 256


class Evidence:
    def __init__(self, logs, results, commands=None):
        self.logs, self.results = logs, results
        self.commands = commands or os.path.join(logs, "commands.log")

    def read(self, path):
        try:
            with open(path, encoding="utf-8", errors="replace") as f:
                return f.read()
        except OSError:
            return None

    def server(self, arm):
        return self.read(os.path.join(self.logs, f"server_gate_{arm}.log"))

    def snapshot(self, arm, tag, when):
        path = os.path.join(self.logs, f"snap_gate_{arm}_{tag}_{when}.json")
        try:
            with open(path) as f:
                return json.load(f)
        except (OSError, ValueError):
            return None

    def result(self, arm, tag):
        path = os.path.join(self.results, f"gate_{arm}_{tag}.json")
        try:
            return sb.load(path)
        except (OSError, ValueError):
            return None

    def metrics_page(self, arm):
        return self.read(os.path.join(self.logs, f"gate_metrics_{arm}.txt"))

    def started_arms(self):
        return [a for a in ARMS if self.server(a) is not None]


# ---------------------------------------------------------------- reading the server log
def config_line(text):
    for line in text.splitlines():
        if "Initializing a V1 LLM engine" in line:
            return line
    return None


def find(pattern, text, flags=0):
    m = re.search(pattern, text, flags)
    return m.group(1) if m else None


def combine(per_arm, started):
    """per_arm: arm -> (status, text). Returns (status, lines)."""
    lines = [f"{arm}: {msg}" for arm, (_, msg) in per_arm.items()]
    missing = [a for a in started if a not in per_arm]
    lines += [f"{a}: not enough evidence in the log to judge this" for a in missing]
    statuses = [s for s, _ in per_arm.values()]
    if FAIL in statuses:
        return FAIL, lines
    if HOLD in statuses:
        return HOLD, lines
    if not statuses:
        return NOT_RUN, lines or ["no server log yet"]
    return PASS, lines


# ---------------------------------------------------------------- the checks
def check_runner(ev, started):
    per = {}
    for arm in started:
        text = ev.server(arm)
        if "Using V2 Model Runner" in text:
            per[arm] = (PASS, "'Using V2 Model Runner' is in the log")
        else:
            why = "" if config_line(text) else " (the log has no config line either: the server probably did not start)"
            per[arm] = (FAIL, f"no 'Using V2 Model Runner' line{why}")
    return combine(per, started)


def check_prefix_caching(ev, started):
    per = {}
    for arm in started:
        text = ev.server(arm)
        line = config_line(text)
        if line is None:
            continue
        value = find(r"enable_prefix_caching=(True|False)", line)
        queries = None
        page = ev.metrics_page(arm)
        if page:
            queries = metrics_tool.total(page, "vllm:prefix_cache_queries")
        if value == "False" and queries in (None, 0.0):
            per[arm] = (PASS, "enable_prefix_caching=False" + ("" if queries is None else ", prefix cache queries 0"))
        elif value == "False":
            per[arm] = (HOLD, f"enable_prefix_caching=False but the server counted {queries:.0f} prefix cache queries")
        else:
            per[arm] = (FAIL, f"enable_prefix_caching={value} in the config line")
    return combine(per, started)


def check_token_budget(ev, started):
    per = {}
    for arm in started:
        text = ev.server(arm)
        if config_line(text) is None:
            continue
        args = find(r"non-default args: (.*)", text)
        batched = find(r"'max_num_batched_tokens': (\d+)", args or "")
        if batched is None or int(batched) != TOKEN_BUDGET:
            per[arm] = (FAIL, f"max_num_batched_tokens is {batched} in the non-default args, not {TOKEN_BUDGET}")
            continue
        scheduled = find(r"max_num_scheduled_tokens is set to (\d+)", text)
        if arm == "off":
            per[arm] = (PASS, f"{TOKEN_BUDGET} in the arguments. The resolved scheduling budget is not printed for this arm, so it stays unconfirmed")
        elif scheduled is None:
            per[arm] = (HOLD, f"{TOKEN_BUDGET} in the arguments, but no 'max_num_scheduled_tokens is set to' line")
        elif int(scheduled) != TOKEN_BUDGET:
            per[arm] = (FAIL, f"max_num_scheduled_tokens resolved to {scheduled}")
        else:
            per[arm] = (PASS, f"{TOKEN_BUDGET} in the arguments and in max_num_scheduled_tokens")
    return combine(per, started)


def graph_facts(text):
    line = config_line(text) or ""
    mode = find(r"'cudagraph_mode': <CUDAGraphMode\.([A-Z_]+)", line)
    captured = sorted(set(re.findall(r"Capturing CUDA graphs \((?:[^)]*?, )?([A-Z_]+)\)", text)))
    overrides = len(re.findall(r"Overriding cudagraph_mode from", text))
    return mode, captured, overrides


def check_graph_mode(ev, started):
    facts, lines = {}, []
    for arm in started:
        text = ev.server(arm)
        if config_line(text) is None:
            continue
        facts[arm] = graph_facts(text)
        mode, captured, overrides = facts[arm]
        lines.append(f"{arm}: cudagraph_mode={mode}, captured {captured or 'nothing found'}, override warnings {overrides}")
    if not facts:
        return NOT_RUN, ["no server log with a config line yet"]
    if any(f[2] for f in facts.values()):
        return FAIL, lines + ["The V1 override warning appeared. That means the V1 path is active."]
    modes = {f[0] for f in facts.values()}
    captures = {tuple(f[1]) for f in facts.values()}
    if len(modes) > 1:
        return HOLD, lines + ["The modes differ between arms. Do not compare speeds until this is understood and a common setting is chosen."]
    if len(captures) > 1:
        return HOLD, lines + ["The same mode, but different graphs were captured on different arms."]
    if captures != {("FULL", "PIECEWISE")}:
        return HOLD, lines + ["The modes match, but both PIECEWISE and FULL graphs were not captured on every arm."]
    return PASS, lines


def counter_delta(ev, arm, tag):
    before, after = ev.snapshot(arm, tag, "before"), ev.snapshot(arm, tag, "after")
    if not before or not after or any(after.get(k) is None for k in metrics_tool.COUNTERS):
        return None
    d = {k: after[k] - (before.get(k) or 0) for k in metrics_tool.COUNTERS}
    d["per_draft"] = d["draft_tokens"] / d["drafts"] if d["drafts"] > 0 else None
    return d


def check_speculation(ev, started):
    per = {}
    for arm in started:
        if arm == "off":
            continue
        text = ev.server(arm)
        line = config_line(text)
        if line is None:
            continue
        method = find(r"SpeculativeConfig\(method='([a-z0-9]+)'", line)
        tokens = find(r"num_spec_tokens=(\d+)", line)
        if method != "eagle3" or tokens is None or int(tokens) != SPEC_TOKENS[arm]:
            per[arm] = (FAIL, f"the config says method={method}, num_spec_tokens={tokens}, expected eagle3 and {SPEC_TOKENS[arm]}")
            continue
        notes, bad = [], False
        for tag in RUNS[arm]:
            d = counter_delta(ev, arm, tag)
            if d is None or not d["drafts"] or d["drafts"] <= 0 or d["accepted_tokens"] <= 0:
                notes.append(f"{tag}: no drafts or no accepted tokens in the counters")
                bad = True
            else:
                notes.append(f"{tag}: {d['drafts']:.0f} drafts, {d['accepted_tokens']:.0f} accepted tokens")
        per[arm] = (FAIL if bad else PASS, "eagle3, " + "; ".join(notes))
    return combine(per, [a for a in started if a != "off"])


def check_dynamic_c04(ev, started):
    if "dynamic" not in started:
        return NOT_RUN, ["the dynamic arm has not run yet"]
    d = counter_delta(ev, "dynamic", "c04")
    if d is None or d["per_draft"] is None:
        return FAIL, ["no usable counters for the concurrency 4 run"]
    line = f"draft tokens per draft: {d['per_draft']:.2f} over {d['drafts']:.0f} drafts (session 1 gave 3.00)"
    if d["per_draft"] >= DYN_C04_MIN:
        return PASS, [line, f"at least {DYN_C04_MIN:.2f}"]
    return HOLD, [line, f"below {DYN_C04_MIN:.2f}. Something other than the table may be limiting K. Look at K selection before anything else."]


def check_dynamic_c32(ev, started):
    if "dynamic" not in started:
        return NOT_RUN, ["the dynamic arm has not run yet"]
    d = counter_delta(ev, "dynamic", "c32")
    if d is None or d["per_draft"] is None:
        return FAIL, ["no usable counters for the concurrency 32 run"]
    line = f"draft tokens per draft: {d['per_draft']:.2f} over {d['drafts']:.0f} drafts (F-003 on V1 gave 1.05)"
    if d["per_draft"] < DYN_C32_CONFIRMED:
        return PASS, [line, f"below {DYN_C32_CONFIRMED}: the F-003 prediction holds on V2"]
    if d["per_draft"] >= DYN_C32_WRONG:
        return FAIL, [line, "close to 3: K is not following the table on V2"]
    return HOLD, [line, "between 1.5 and 2.5: understand it before trusting the table lookup"]


def check_failed_requests(ev, started):
    per = {}
    for arm in started:
        notes, status = [], PASS
        for tag in RUNS[arm]:
            d = ev.result(arm, tag)
            if d is None:
                notes.append(f"{tag}: no result file")
                status = FAIL
                continue
            ok = sum(sb.good_mask(d))
            wanted = d.get("num_prompts")
            if wanted is None or ok != wanted:
                notes.append(f"{tag}: {ok} ok of {wanted} prompts")
                status = FAIL
            else:
                notes.append(f"{tag}: {ok} of {wanted} ok")
        per[arm] = (status, "; ".join(notes))
    return combine(per, started)


def bench_command(commands_text, name):
    """The logged benchmark command for one run, without its result file name. None if not found."""
    found = None
    for line in (commands_text or "").splitlines():
        if "bench serve" in line and f"--result-filename {name}.json" in line:
            found = line
    if found is None:
        return None
    words = shlex.split(found.split("] ", 1)[1])
    i = words.index("--result-filename")
    return tuple(words[:i] + words[i + 2:])


def agreement(a, b):
    ma, mb = sb.good_mask(a), sb.good_mask(b)
    both = [i for i in range(len(a["generated_texts"])) if ma[i] and mb[i]]
    same = sum(a["generated_texts"][i] == b["generated_texts"][i] for i in both)
    return same, len(both)


def cap_share(d):
    good = [n for n, ok in zip(d["output_lens"], sb.good_mask(d), strict=True) if ok]
    return 100 * sum(n >= CAP for n in good) / len(good) if good else None


def options(command):
    """option name -> value for a logged command, so two commands can be compared by option."""
    found, words = {}, list(command)
    for i, w in enumerate(words):
        if w.startswith("--"):
            nxt = words[i + 1] if i + 1 < len(words) and not words[i + 1].startswith("--") else ""
            found[w] = nxt
    return found


def what_differs(a, b):
    oa, ob = options(a), options(b)
    return [f"{k}: {oa.get(k, '(absent)')} vs {ob.get(k, '(absent)')}" for k in sorted(set(oa) | set(ob)) if oa.get(k) != ob.get(k)]


def check_outputs(ev, started):
    """Compare outputs only between runs made the same way (same command, same input lengths).

    Runs that were made differently are recorded as not comparable. They are never judged
    against the others, because a different workload is not evidence of an output problem.
    """
    runs = {a: ev.result(a, "c08") for a in SAME_PROMPT_ARMS}
    runs = {a: d for a, d in runs.items() if d is not None and "generated_texts" in d and "input_lens" in d}
    if len(runs) < 2:
        return NOT_RUN, ["needs at least two of the no-speculation, K=1 and K=3 runs at concurrency 8"]
    lines, status = [], PASS

    commands_text = ev.read(ev.commands)
    cmds = {a: bench_command(commands_text, f"gate_{a}_c08") for a in runs}
    sha = ev.read(os.path.join(ev.logs, "gate_dataset.sha256"))
    lines.append("dataset checksum: " + (sha.split()[0][:16] + "..." if sha else "not recorded"))

    # Zero-token outputs are a problem whatever the workload was.
    for arm, d in runs.items():
        zero = sum(1 for n, ok in zip(d["output_lens"], sb.good_mask(d), strict=True) if ok and n == 0)
        if zero:
            lines.append(f"{arm}: {zero} outputs with zero tokens")
            status = HOLD

    groups = {}
    for arm, d in runs.items():
        if cmds[arm] is None:
            lines.append(f"{arm}: not compared. Its benchmark command is not in commands.log, so I cannot show it was made the same way")
        else:
            groups.setdefault((cmds[arm], tuple(d["input_lens"])), []).append(arm)
    comparable = [g for g in groups.values() if len(g) >= 2]
    if not comparable:
        lines.append("no two runs were made the same way, so no output comparison was made. Nothing is judged")
        for (cmd, lens), arms in groups.items():
            for other_cmd, other_lens in groups:
                if (other_cmd, other_lens) != (cmd, lens):
                    diffs = what_differs(cmd, other_cmd) or ["the per-request input lengths"]
                    lines.append(f"{arms[0]} differs from another run in: {'; '.join(diffs[:4])}")
                    break
        return (HOLD if status == HOLD else NOT_RUN), lines

    biggest = max(comparable, key=len)
    for arm in [a for g in groups.values() if len(g) == 1 for a in g]:
        base = next(c for c, lens in groups if biggest[0] in groups[(c, lens)])
        diffs = what_differs(cmds[arm], base) or ["the per-request input lengths"]
        lines.append(f"{arm}: not compared. It was made differently from {', '.join(biggest)}: {'; '.join(diffs[:4])}. Recorded, not judged")

    for group in comparable:
        names = ", ".join(group)
        lines.append(f"{names}: same benchmark command (apart from the result file name) and same input lengths in order. "
                     "With the same dataset this is strong evidence of the same prompts, not proof")
        shares = {a: cap_share(runs[a]) for a in group}
        shown = ", ".join(f"{a} {v:.0f}%" for a, v in shares.items() if v is not None)
        lines.append(f"share of outputs cut at {CAP} tokens: {shown}")
        values = [v for v in shares.values() if v is not None]
        if values and max(values) - min(values) > CAP_SPREAD_LIMIT:
            lines.append(f"the share differs by more than {CAP_SPREAD_LIMIT:.0f} points between runs on the same prompts. Look at why")
            status = HOLD
        for i, x in enumerate(group):
            for y in group[i + 1:]:
                same, total = agreement(runs[x], runs[y])
                lines.append(f"identical text, {x} vs {y}: {same} of {total} ({100 * same / max(total, 1):.0f}%). Recorded, not judged")
    return status, lines


def check_resources(ev, started):
    per = {}
    for arm in started:
        text = ev.server(arm)
        # The script stops each server at the end, and vLLM prints a Traceback while it
        # shuts down (session 1 did too). Only what came before that counts.
        running = text.split("[shutdown]")[0]
        bad = len(re.findall(r"out of memory|OutOfMemory|Traceback", running, re.I))
        if bad:
            per[arm] = (FAIL, f"{bad} lines with 'out of memory' or 'Traceback' in the log")
            continue
        kv = find(r"GPU KV cache size: ([\d,]+) tokens", text)
        graph = re.search(r"Graph capturing finished in (\d+) secs, took ([\d.]+) GiB", text)
        smi = os.path.exists(os.path.join(ev.logs, f"gate_nvidia_{arm}_up.txt"))
        facts = f"KV cache {kv or 'not found'} tokens"
        facts += f", graphs {graph.group(2)} GiB in {graph.group(1)} s" if graph else ", graph memory line not found"
        facts += ", nvidia-smi saved" if smi else ", nvidia-smi NOT saved"
        status = PASS
        if kv is None or graph is None:
            status = HOLD
        ref = SESSION1_KV_TOKENS.get(arm)
        if kv and ref:
            drop = 1 - int(kv.replace(",", "")) / ref
            facts += f" (session 1: {ref:,}, change {-100 * drop:+.1f}%)"
            if drop > KV_DROP_LIMIT:
                status = HOLD
        per[arm] = (status, facts)
    return combine(per, started)


CHECKS = [
    ("Model Runner V2 is the runner", check_runner),
    ("Prefix caching is off", check_prefix_caching),
    ("Token budget is 2048", check_token_budget),
    ("CUDA graph mode", check_graph_mode),
    ("EAGLE-3 works on every speculative arm", check_speculation),
    ("Dynamic SD at concurrency 4", check_dynamic_c04),
    ("Dynamic SD at concurrency 32", check_dynamic_c32),
    ("No failed requests", check_failed_requests),
    ("Output consistency (recorded)", check_outputs),
    ("GPU memory and resources", check_resources),
]

NEXT_ACTION = {
    PASS: "Gate accepted. Prepare for the controlled benchmark.",
    HOLD: "Investigate the specific discrepancy above before interpreting any performance number.",
    FAIL: "The evidence is saved. Diagnose the V2 problem above before even considering the V1 fallback. Nothing was switched.",
}


def run_checks(ev):
    started = ev.started_arms()
    results = []
    for i, (name, fn) in enumerate(CHECKS, start=1):
        status, lines = fn(ev, started)
        results.append((i, name, status, lines))
    return started, results


def overall(results, started):
    statuses = [r[2] for r in results]
    if FAIL in statuses:
        return FAIL
    if HOLD in statuses:
        return HOLD
    if len(started) < len(ARMS) or NOT_RUN in statuses:
        return "INCOMPLETE"
    return PASS


def print_report(started, results):
    print(f"V2 gate report. Arms with a server log: {', '.join(started) or 'none'}")
    print()
    for i, name, status, lines in results:
        print(f"[{status}] {i}. {name}")
        for line in lines:
            print(f"        {line}")
    print()
    final = overall(results, started)
    if final == "INCOMPLETE":
        missing = [a for a in ARMS if a not in started]
        if missing:
            print(f"Result so far: nothing wrong, but not finished. Arms not run yet: {', '.join(missing)}.")
        else:
            print("Result so far: nothing wrong, but not finished. Every arm has run, yet a check could not be made (see NOT RUN above).")
    else:
        print(f"Result: {final}")
        print(NEXT_ACTION[final])
    return final


def main(argv=None):
    work = os.environ.get("WORK", "/workspace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", default=os.path.join(work, "logs"))
    ap.add_argument("--results", default=os.path.join(work, "results", "v2gate"))
    a = ap.parse_args(argv)
    started, results = run_checks(Evidence(a.logs, a.results))
    final = print_report(started, results)
    sys.exit({PASS: 0, FAIL: 1, HOLD: 2, "INCOMPLETE": 3}[final])


if __name__ == "__main__":
    main()
