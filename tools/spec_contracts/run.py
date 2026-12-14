"""Run the contract checks against one running vLLM server and report.

    python tools/spec_contracts/run.py --base-url http://localhost:8000 \
        --model Qwen/Qwen3-8B --server k3 --max-k 3 --out results/contracts/k3

--server is a label (off, k3, dynamic). --max-k is the server's
num_speculative_tokens (0 without speculation): it turns the per-request
speculation-metrics checks on, which need the server flag
--per-request-spec-decode-metrics detailed. --k-tiers LOW,HIGH,SWITCH runs the
Dynamic SD load diagnostic; for the table [[1,8,3],[9,64,1]] that is 3,1,9. While it
runs, /metrics is sampled so the report can show whether the load really crossed
the switch point.

If any answer comes from fake_server.py (it marks every answer with a header),
the report and results.json say SYNTHETIC: those failures were injected on purpose.

Exit status: 0 when there is no new failure, 1 when there is at least one. Failures
that match a known upstream issue are reported but do not change the exit status.

Everything sent and received is kept in <out>/raw.jsonl, and every result in
<out>/results.json, so a failure can be checked again later without a GPU.
"""
import argparse
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

FAKE_HEADER = "X-Spec-Contracts-Fake"
RUNNING = re.compile(r"^vllm:num_requests_running(?:\{[^}]*\})?\s+([0-9.eE+-]+)", re.M)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import checks as ck  # noqa: E402
import plan  # noqa: E402
import responses  # noqa: E402


def post(base_url, payload, timeout=300):
    """POST one chat request; return a normalised Response."""
    url = base_url.rstrip("/") + "/v1/chat/completions"
    data = json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            status, text, fake = r.status, r.read().decode(), r.headers.get(FAKE_HEADER)
    except urllib.error.HTTPError as e:
        status, text, fake = e.code, e.read().decode(errors="replace"), e.headers.get(FAKE_HEADER)
    if payload.get("stream"):
        expect_usage = bool((payload.get("stream_options") or {}).get("include_usage"))
        resp = responses.from_sse(status, text, expect_usage)
    else:
        resp = responses.from_json(status, text)
    resp.synthetic = bool(fake)
    return resp


class LoadSampler:
    """Reads vllm:num_requests_running from /metrics every `every` seconds; keeps the peak."""

    def __init__(self, base_url, every=0.1, threshold=None):
        self.url, self.every, self.threshold = base_url.rstrip("/") + "/metrics", every, threshold
        self.peak, self._stop = None, threading.Event()
        self.samples = []
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _loop(self):
        while not self._stop.is_set():
            try:
                with urllib.request.urlopen(self.url, timeout=5) as r:
                    values = [float(v) for v in RUNNING.findall(r.read().decode())]
                if values:
                    running = int(sum(values))
                    self.samples.append(running)
                    self.peak = max(self.peak or 0, running)
            except (OSError, ValueError):
                pass
            self._stop.wait(self.every)

    def share_at_or_above(self, n):
        """Share of samples with at least n requests running (None if nothing was read)."""
        if not self.samples:
            return None
        return sum(s >= n for s in self.samples) / len(self.samples)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        time.sleep(self.every)
        self._stop.set()
        self._thread.join()


def run_checks(case, resp, ctx):
    """Apply the checks a case asks for, plus the ones every response gets."""
    cid, req = case["case_id"], case["payload"]
    if "rejected" in case.get("checks", []):
        return ck.check_rejected(cid, req, resp)
    out = ck.check_http_ok(cid, req, resp)
    if resp.http_status != 200:
        return out
    out += ck.check_stream_protocol(cid, req, resp)
    for name in case.get("checks", []):
        if name == "max_tokens":
            out += ck.check_max_tokens(cid, req, resp)
        elif name == "stop_token":
            out += ck.check_stop_token(cid, req, resp)
        elif name == "stop_string":
            out += ck.check_stop_string(cid, req, resp, metrics_requested=ctx["max_k"] > 0)
        elif name == "min_tokens":
            out += ck.check_min_tokens(cid, req, resp, ctx["eos_ids"], case.get("baseline_len"))
        elif name == "usage":
            out += ck.check_usage(cid, req, resp)
        elif name == "choices":
            out += ck.check_choices(cid, req, resp)
    if ctx["max_k"] > 0:
        out += ck.check_spec_metrics(cid, req, resp, ctx["max_k"])
    return out


def run(base_url, model, server, max_k, out_dir, k_tiers=None, post_fn=post, log=print,
        heavy=16):
    os.makedirs(out_dir, exist_ok=True)
    raw = open(os.path.join(out_dir, "raw.jsonl"), "w")
    raw_lock = threading.Lock()  # the heavy-load group sends from several threads

    sent = []

    def send(case):
        resp = post_fn(base_url, case["payload"])
        with raw_lock:
            sent.append(resp)
            raw.write(json.dumps({"case_id": case["case_id"], "request": case["payload"],
                                  "status": resp.http_status, "body": resp.raw}) + "\n")
            raw.flush()  # keep the evidence if the run is killed at the time limit
        return resp

    results = []
    ctx = {"max_k": max_k, "eos_ids": set()}

    baseline = {c["case_id"]: send(c) for c in plan.baseline_cases(model)}
    for cid, resp in baseline.items():
        results += ck.check_http_ok(cid, {}, resp)
        if max_k > 0 and resp.http_status == 200:
            results += ck.check_spec_metrics(cid, {"n": 1}, resp, max_k)
    d = plan.derive(baseline)
    ctx["eos_ids"] = d["eos_ids"]
    log(f"derived from the baseline: stop token {d['stop_token']} ({d['source'].get('stop_token')}), "
        f"stop string {d['stop_string']!r} ({d['source'].get('stop_string')}), "
        f"short answer length {d['short_len']}, EOS ids {sorted(d['eos_ids'])}")

    for case in plan.contract_cases(model, d):
        if "not_exercised" in case:
            results.append(ck.Result(case["case_id"], case["case_id"], ck.NOT_EXERCISED,
                                     case["not_exercised"]))
            continue
        results += run_checks(case, send(case), ctx)

    if k_tiers:
        low_k, high_k, switch_at = k_tiers
        light_cases, heavy_cases = plan.k_tier_cases(model, heavy=heavy)
        with LoadSampler(base_url) as light_load:
            light_resps = [send(c) for c in light_cases]
        with LoadSampler(base_url) as heavy_load:
            with ThreadPoolExecutor(max_workers=len(heavy_cases)) as pool:
                heavy_resps = list(pool.map(send, heavy_cases))
        for case, resp in zip(light_cases + heavy_cases, light_resps + heavy_resps):
            results += run_checks(case, resp, ctx)
        results += ck.check_k_tiers("k_tiers", light_resps, heavy_resps, low_k, high_k, switch_at,
                                    (light_load.peak, light_load.share_at_or_above(switch_at)),
                                    (heavy_load.peak, heavy_load.share_at_or_above(switch_at)),
                                    light_concurrency=1)  # light requests go one at a time

    raw.close()
    synthetic = any(r.synthetic for r in sent)
    with open(os.path.join(out_dir, "results.json"), "w") as f:
        json.dump({"server": server, "model": model, "synthetic": synthetic,
                   "derived": {**d, "eos_ids": sorted(d["eos_ids"])},
                   "results": [r.__dict__ for r in results]}, f, indent=1)
    log(report(server, results, synthetic))
    return results


SYNTHETIC_BANNER = ("SYNTHETIC RUN against tools/spec_contracts/fake_server.py: every failure "
                    "below was injected on purpose to test the checker. None is a vLLM finding.")


def report(server, results, synthetic=False):
    lines = [f"\n== {server}: {len(results)} results"]
    if synthetic:
        lines.insert(0, "\n" + SYNTHETIC_BANNER)
    by = {}
    for r in results:
        by.setdefault(r.contract, {}).setdefault(r.status, 0)
        by[r.contract][r.status] += 1
    lines.append(f"{'contract':26s} {'PASSED':>7s} {'FAILED':>7s} {'NOT_EXERCISED':>14s}")
    for name in sorted(by):
        s = by[name]
        lines.append(f"{name:26s} {s.get(ck.PASSED, 0):7d} {s.get(ck.FAILED, 0):7d} "
                     f"{s.get(ck.NOT_EXERCISED, 0):14d}")
    new = [r for r in results if r.status == ck.FAILED and not r.known_issue]
    known = [r for r in results if r.status == ck.FAILED and r.known_issue]
    lines.append(f"\nNew failures: {len(new)}")
    lines += [f"  {r.case_id} / {r.contract}: {r.detail}" for r in new]
    lines.append(f"Failures matching known upstream issues: {len(known)}")
    lines += [f"  {r.case_id} / {r.contract}: #{r.known_issue} ({ck.KNOWN_ISSUES[r.known_issue]}): {r.detail}"
              for r in known]
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--server", required=True)
    ap.add_argument("--max-k", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--k-tiers", help="LOW,HIGH,SWITCH: expected drafts per step at light and "
                    "heavy load, and the running-request count where the table switches")
    a = ap.parse_args(argv)
    tiers = tuple(int(x) for x in a.k_tiers.split(",")) if a.k_tiers else None
    results = run(a.base_url, a.model, a.server, a.max_k, a.out, tiers)
    return exit_status(results)


def exit_status(results):
    """1 if any failure is new (not a known upstream issue), else 0."""
    return 1 if any(r.status == ck.FAILED and not r.known_issue for r in results) else 0


if __name__ == "__main__":
    sys.exit(main())
