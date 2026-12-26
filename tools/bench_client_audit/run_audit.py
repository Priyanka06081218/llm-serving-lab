"""Scenarios and expected answers for audit #2. Expected values are derived from
the script alone, using vLLM's documented definitions:
  TTFT    = request start -> first token-bearing event
  ITL     = gaps between consecutive token-bearing events
  latency = request start -> last token-bearing event (usage-only events excluded)
  TPOT    = (latency - TTFT) / (output_tokens - 1)
"""

import asyncio
import json

from harness import SCRIPTS, run_one, start_server, summary

TOL = 0.025  # seconds


def tok(text):
    return {"kind": "tok", "text": text}


def one_token_per_event():
    s = [(0.200, tok("t0"))] + [(0.050, tok(f" t{i}")) for i in range(1, 10)]
    s += [(0.300, {"kind": "usage", "n": 10}), (0.0, "[DONE]")]
    return s


def three_tokens_per_event():
    s = [(0.200, tok("a b c"))] + [(0.050, tok(" d e f")) for _ in range(3)]
    s += [(0.300, {"kind": "usage", "n": 12}), (0.0, "[DONE]")]
    return s


def non_token_events(chat):
    s = [(0.100, {"kind": "role"})] if chat else [(0.100, ": ping")]
    s += [(0.050, ": ping"), (0.050, tok("t0"))]
    s += [(0.050, tok(f" t{i}")) for i in range(1, 5)]
    s += [(0.300, {"kind": "usage", "n": 5}), (0.0, "[DONE]")]
    return s


EXPECT = {
    "one_per_event": dict(ttft=0.200, latency=0.650, n_itl=9, output_tokens=10, tpot=0.050),
    "three_per_event": dict(ttft=0.200, latency=0.350, n_itl=3, output_tokens=12, tpot=0.15 / 11),
    "non_token": dict(ttft=0.200, latency=0.400, n_itl=4, output_tokens=5, tpot=0.050),
}

CASES = [
    # (case name, scenario script, expectation key, wire style)
    ("1 one token per event", one_token_per_event, "one_per_event", "standard"),
    ("2 three tokens per event", three_tokens_per_event, "three_per_event", "standard"),
    ("3 non-token events", None, "non_token", "standard"),
    ("4a SSE: data: without space", one_token_per_event, "one_per_event", "no_space"),
    ("4b SSE: CRLF line endings", one_token_per_event, "one_per_event", "crlf"),
    ("4c SSE: id line before data", one_token_per_event, "one_per_event", "with_id"),
    ("4d SSE: event line before data", one_token_per_event, "one_per_event", "with_event"),
]


def check(got, exp):
    problems = []
    if not got["success"]:
        return ["request marked FAILED"]
    for k in ("ttft", "latency"):
        if abs(got[k] - exp[k]) > TOL:
            problems.append(f"{k} {got[k]} vs expected {exp[k]}")
    for k in ("n_itl", "output_tokens"):
        if got[k] != exp[k]:
            problems.append(f"{k} {got[k]} vs expected {exp[k]}")
    if got["tpot"] is not None and abs(got["tpot"] - exp["tpot"]) > TOL / max(1, exp["output_tokens"] - 1) * 2:
        problems.append(f"tpot {got['tpot']} vs expected {round(exp['tpot'], 4)}")
    return problems


async def main():
    runner = await start_server()
    results = []
    try:
        for name, script_fn, key, style in CASES:
            for endpoint in ("completions", "chat"):
                script = script_fn() if script_fn else non_token_events(endpoint == "chat")
                scen = f"{name.split()[0]}-{endpoint}"
                SCRIPTS[scen] = (script, style)
                got = summary(await run_one(endpoint, scen))
                problems = check(got, EXPECT[key])
                results.append(dict(case=name, endpoint=endpoint, ok=not problems,
                                    problems=problems, got=got))
                flag = "PASS" if not problems else "FAIL"
                print(f"{flag}  {name:34s} {endpoint:11s} "
                      f"ttft={got['ttft']} lat={got['latency']} itl_n={got['n_itl']} "
                      f"tok={got['output_tokens']} tpot={got['tpot']}"
                      + ("" if not problems else f"  <- {'; '.join(problems)}"))
                if got["error"]:
                    print(f"      error: {got['error']}")
    finally:
        await runner.cleanup()
    json.dump(results, open("results_run1.json", "w"), indent=1)


asyncio.run(main())
