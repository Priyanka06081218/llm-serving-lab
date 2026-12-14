"""Output contracts that speculative decoding must not break, as pure checks.

Each check looks at one request and its normalised response (see responses.py)
and returns Result objects with one of three outcomes:

  PASSED         the condition happened and vLLM behaved as its code says it should
  FAILED         the condition happened and the behaviour broke the contract
  NOT_EXERCISED  the condition never happened, so this run says nothing about it

A check never reports PASSED for a condition it did not see. Whether a stop
condition happened is read from finish_reason, stop_reason and token_ids, never
from the prompt and never from the text alone (the text hides stop strings).

The rules follow vLLM at commit b0632a4 (12 Dec 2026):
  - a stop token or EOS is the last token id; nothing follows it
    (vllm/v1/core/sched/utils.py check_stop; scheduler.py trims the step)
  - a stop token wins over max_tokens when both land on the same token
  - a stop string is cut from the text, or kept at the very end when
    include_stop_str_in_output is true (vllm/v1/engine/detokenizer.py)
  - min_tokens masks stop tokens until min_tokens tokens exist
    (vllm/v1/worker/gpu/sample/logit_bias.py)
  - non-streaming usage.completion_tokens is len(token_ids)
    (vllm/entrypoints/openai/chat_completion/serving.py)
"""
from dataclasses import dataclass

PASSED = "PASSED"
FAILED = "FAILED"
NOT_EXERCISED = "NOT_EXERCISED"

# Upstream problems we already know about. A failure that matches one of these
# is reported under that number, so a reproduction is never taken for a new bug.
KNOWN_ISSUES = {
    "70291": "per-request speculative-decoding metrics are missing when a stop "
             "string ends generation (fix proposed in PR #70292)",
    "61661": "Prometheus generation-token stats count tokens trimmed past a stop "
             "string (open PR #61661); the response checks here do not read those stats",
}


@dataclass
class Result:
    case_id: str
    contract: str
    status: str
    detail: str = ""
    known_issue: str | None = None


def _choices(resp):
    return sorted(resp.choices, key=lambda c: c.index)


def _missing_token_ids(case_id, contract, resp):
    missing = [c.index for c in resp.choices if c.token_ids is None]
    if missing:
        return Result(case_id, contract, FAILED,
                      f"no token_ids for choices {missing}; the request must set "
                      "return_token_ids (harness problem, not a vLLM finding)")
    return None


def check_http_ok(case_id, req, resp):
    if resp.http_status == 200:
        return [Result(case_id, "http_ok", PASSED, "HTTP 200")]
    return [Result(case_id, "http_ok", FAILED, f"HTTP {resp.http_status}: {resp.error_text[:200]}")]


def check_max_tokens(case_id, req, resp):
    """Never more than max_tokens tokens; exactly max_tokens when capped by length."""
    contract = "max_tokens"
    bad = _missing_token_ids(case_id, contract, resp)
    if bad:
        return [bad]
    limit = req["max_tokens"]
    out = []
    for c in _choices(resp):
        n = len(c.token_ids)
        if n > limit:
            out.append(Result(case_id, contract, FAILED,
                              f"choice {c.index}: {n} tokens > max_tokens {limit}"))
        elif c.finish_reason == "length":
            if n == limit:
                out.append(Result(case_id, contract, PASSED,
                                  f"choice {c.index}: stopped at exactly {limit} tokens"))
            else:
                out.append(Result(case_id, contract, FAILED,
                                  f"choice {c.index}: finish_reason length after {n} "
                                  f"tokens, max_tokens {limit}"))
        else:
            out.append(Result(case_id, contract, NOT_EXERCISED,
                              f"choice {c.index}: finished by '{c.finish_reason}' "
                              f"after {n} tokens, before the cap"))
    return out


def check_stop_token(case_id, req, resp):
    """A configured stop token ends generation at that token, and only there."""
    contract = "stop_token_ids"
    bad = _missing_token_ids(case_id, contract, resp)
    if bad:
        return [bad]
    stop_ids = set(req.get("stop_token_ids") or [])
    out = []
    for c in _choices(resp):
        hit = [i for i, t in enumerate(c.token_ids) if t in stop_ids]
        if isinstance(c.stop_reason, int) and c.stop_reason in stop_ids:
            problems = []
            if c.finish_reason != "stop":
                problems.append(f"finish_reason {c.finish_reason!r}, expected 'stop'")
            if not c.token_ids or c.token_ids[-1] != c.stop_reason:
                problems.append("the stop token is not the last token id")
            if any(i != len(c.token_ids) - 1 for i in hit):
                problems.append(f"a stop token also appears earlier, at positions {hit[:-1]}")
            out.append(Result(case_id, contract, FAILED if problems else PASSED,
                              f"choice {c.index}: " + ("; ".join(problems) or
                              f"stopped on token {c.stop_reason} at position {len(c.token_ids) - 1}")))
        elif hit:
            out.append(Result(case_id, contract, FAILED,
                              f"choice {c.index}: stop token generated at positions {hit} "
                              f"but stop_reason is {c.stop_reason!r} and finish_reason "
                              f"{c.finish_reason!r}"))
        else:
            out.append(Result(case_id, contract, NOT_EXERCISED,
                              f"choice {c.index}: no configured stop token was generated"))
    return out


def check_stop_string(case_id, req, resp, metrics_requested=False):
    """A stop string ends generation at its first occurrence and is cut (or kept at the end)."""
    contract = "stop_string"
    stops = req.get("stop") or []
    if isinstance(stops, str):
        stops = [stops]
    keep = bool(req.get("include_stop_str_in_output"))
    out = []
    for c in _choices(resp):
        text = c.text or ""
        if isinstance(c.stop_reason, str):
            problems = []
            if c.stop_reason not in stops:
                problems.append(f"stop_reason {c.stop_reason!r} is not one of the configured stops")
            if c.finish_reason != "stop":
                problems.append(f"finish_reason {c.finish_reason!r}, expected 'stop'")
            for s in stops:
                at = text.find(s)
                if keep:
                    if s == c.stop_reason and not text.endswith(s):
                        problems.append("include_stop_str_in_output is set but the text "
                                        "does not end with the stop string")
                    if at != -1 and at + len(s) != len(text):
                        problems.append(f"{s!r} occurs before the end of the text (at {at})")
                elif at != -1:
                    problems.append(f"{s!r} is still in the text (at {at}) although "
                                    "include_stop_str_in_output is false")
            known = None
            if metrics_requested and resp.spec_metrics is None and len(resp.choices) == 1:
                problems.append("per-request speculative-decoding metrics are missing")
                known = "70291"
            out.append(Result(case_id, contract, FAILED if problems else PASSED,
                              f"choice {c.index}: " + ("; ".join(problems) or
                              f"stopped on {c.stop_reason!r}, text cut correctly"),
                              known_issue=known if problems == ["per-request speculative-decoding metrics are missing"] else None))
        else:
            leaked = [s for s in stops if s in text]
            if leaked:
                out.append(Result(case_id, contract, FAILED,
                                  f"choice {c.index}: text contains {leaked} but generation "
                                  f"ended with stop_reason {c.stop_reason!r}, "
                                  f"finish_reason {c.finish_reason!r}"))
            else:
                out.append(Result(case_id, contract, NOT_EXERCISED,
                                  f"choice {c.index}: no stop string appeared"))
    return out


def check_min_tokens(case_id, req, resp, stop_like_ids, baseline_len=None):
    """No stop token before min_tokens tokens exist; exercised only if the model wanted to stop earlier.

    stop_like_ids: EOS and stop token ids the server can stop on (EOS is learned
    from the baseline run). baseline_len: how many tokens the same prompt produced
    without min_tokens. If the baseline already ran past min_tokens, the mask was
    never needed and the result is NOT_EXERCISED, unless a violation is seen.
    """
    contract = "min_tokens"
    bad = _missing_token_ids(case_id, contract, resp)
    if bad:
        return [bad]
    m = req.get("min_tokens") or 0
    stop_like = set(stop_like_ids) | set(req.get("stop_token_ids") or [])
    out = []
    for c in _choices(resp):
        early = [i for i, t in enumerate(c.token_ids) if t in stop_like and i < m - 1]
        # min_tokens <= max_tokens is required (vLLM rejects the rest), so a finished
        # answer shorter than min_tokens is wrong whether it ended by 'stop' or 'length'.
        short = len(c.token_ids) < m and c.finish_reason in ("stop", "length")
        if early or short:
            what = []
            if early:
                what.append(f"stop-like token at positions {early}, before min_tokens {m}")
            if short:
                what.append(f"finished with {c.finish_reason!r} after {len(c.token_ids)} tokens "
                            f"< min_tokens {m}")
            out.append(Result(case_id, contract, FAILED, f"choice {c.index}: " + "; ".join(what)))
        elif baseline_len is not None and baseline_len < m:
            out.append(Result(case_id, contract, PASSED,
                              f"choice {c.index}: baseline stopped after {baseline_len} tokens; "
                              f"with min_tokens {m} it produced {len(c.token_ids)}"))
        else:
            out.append(Result(case_id, contract, NOT_EXERCISED,
                              f"choice {c.index}: no evidence the model wanted to stop before {m} tokens"))
    return out


def check_rejected(case_id, req, resp, contract="invalid_request_rejected"):
    """An invalid request (for example min_tokens > max_tokens) must get HTTP 400."""
    if resp.http_status == 400:
        return [Result(case_id, contract, PASSED, "HTTP 400 as expected")]
    return [Result(case_id, contract, FAILED, f"expected HTTP 400, got {resp.http_status}")]


def check_usage(case_id, req, resp):
    """usage.completion_tokens equals the generated token ids (and the streamed ones)."""
    contract = "usage"
    bad = _missing_token_ids(case_id, contract, resp)
    if bad:
        return [bad]
    if resp.usage is None:
        return [Result(case_id, contract, FAILED, "no usage in the response")]
    total = sum(len(c.token_ids) for c in resp.choices)
    problems = []
    if resp.usage.get("completion_tokens") != total:
        problems.append(f"completion_tokens {resp.usage.get('completion_tokens')} != "
                        f"{total} token ids")
    p, ct = resp.usage.get("prompt_tokens"), resp.usage.get("completion_tokens")
    if not p or p <= 0:
        problems.append(f"prompt_tokens {p!r}")
    if p is not None and ct is not None and resp.usage.get("total_tokens") != p + ct:
        problems.append("total_tokens != prompt_tokens + completion_tokens")
    return [Result(case_id, contract, FAILED if problems else PASSED,
                   "; ".join(problems) or f"{total} completion tokens, consistent")]


def check_choices(case_id, req, resp):
    """n choices come back, with indices 0..n-1."""
    n = req.get("n") or 1
    idx = sorted(c.index for c in resp.choices)
    if idx == list(range(n)):
        return [Result(case_id, "choices", PASSED, f"{n} choice(s)")]
    return [Result(case_id, "choices", FAILED, f"expected indices 0..{n - 1}, got {idx}")]


def check_stream_protocol(case_id, req, resp):
    """For streamed responses: problems found while parsing the event stream."""
    if not resp.streamed:
        return []
    if resp.stream_errors:
        return [Result(case_id, "stream_protocol", FAILED, "; ".join(resp.stream_errors))]
    return [Result(case_id, "stream_protocol", PASSED, "well-formed stream")]


def check_spec_metrics(case_id, req, resp, max_k, required=True):
    """Per-request speculation metrics are internally consistent.

    Per step: 0 <= accepted <= verified <= drafted <= max_k. Totals equal the sums
    of the per-step arrays, the histogram counts every step, and accepted drafts
    never exceed the generated tokens. Only reported by vLLM for n == 1.
    """
    contract = "spec_metrics"
    if (req.get("n") or 1) != 1:
        return []
    m = resp.spec_metrics
    if m is None:
        stop_ended = any(isinstance(c.stop_reason, str) for c in resp.choices)
        if not required:
            return [Result(case_id, contract, NOT_EXERCISED, "metrics not requested")]
        return [Result(case_id, contract, FAILED, "metrics.speculative_decoding is missing",
                       known_issue="70291" if stop_ended else None)]
    acc, ver, dra = (m.get("per_step_accepted"), m.get("per_step_verified"),
                     m.get("per_step_drafted"))
    if acc is None or ver is None or dra is None:
        return [Result(case_id, contract, FAILED,
                       "per-step arrays are missing; the server needs "
                       "--per-request-spec-decode-metrics detailed")]
    problems = []
    if not (len(acc) == len(ver) == len(dra)):
        problems.append(f"per-step arrays differ in length {len(acc)}/{len(ver)}/{len(dra)}")
    for i, (a, v, d) in enumerate(zip(acc, ver, dra)):
        if not (0 <= a <= v <= d <= max_k):
            problems.append(f"step {i}: accepted {a}, verified {v}, drafted {d}, max K {max_k}")
            break
    if m.get("num_spec_steps") != len(dra):
        problems.append(f"num_spec_steps {m.get('num_spec_steps')} != {len(dra)} steps")
    if m.get("num_draft_tokens") != sum(dra):
        problems.append(f"num_draft_tokens {m.get('num_draft_tokens')} != sum {sum(dra)}")
    if m.get("num_verified_draft_tokens") != sum(ver):
        problems.append(f"num_verified_draft_tokens {m.get('num_verified_draft_tokens')} != sum {sum(ver)}")
    if m.get("num_accepted_draft_tokens") != sum(acc):
        problems.append(f"num_accepted_draft_tokens {m.get('num_accepted_draft_tokens')} != sum {sum(acc)}")
    hist = m.get("acceptance_histogram") or []
    if sum(hist) != len(dra):
        problems.append(f"histogram counts {sum(hist)} steps, arrays have {len(dra)}")
    if resp.choices and resp.choices[0].token_ids is not None and \
            sum(acc) > len(resp.choices[0].token_ids):
        problems.append(f"{sum(acc)} accepted drafts > {len(resp.choices[0].token_ids)} tokens")
    return [Result(case_id, contract, FAILED if problems else PASSED,
                   "; ".join(problems) or f"{len(dra)} steps, consistent")]


def check_k_tiers(case_id, low_resps, high_resps, low_k, high_k, switch_at,
                  light_load, heavy_load, light_concurrency=None):
    """Dynamic SD diagnostic: were both draft lengths of the table really used?

    light_load and heavy_load are (peak, share) from sampling vllm:num_requests_running
    on /metrics every 0.1 s: the most requests seen running, and the share of samples
    at or above switch_at. Samples can miss short spikes, so they are evidence, not a
    bound. The table switches on the requests *scheduled* in a step, which the run
    cannot see. What can be said:

    - light_concurrency is the most requests the client itself had in flight during
      the light phase (run.py sends them one at a time, so 1). With the checker as the
      server's only client, no step can schedule more than that. If it is below
      switch_at, the table must give low_k, so mostly other draft lengths is a real
      contradiction: FAILED. Without light_concurrency nothing is a bound, and an
      unexpected draft length is only NOT_EXERCISED.
    - Heavy load proves nothing about any single step: many requests running does
      not mean many were scheduled. If high_k is not the usual draft length there,
      the result is NOT_EXERCISED, a lead that needs scheduler-level evidence.

    PASSED means both draft lengths were used as the table predicts in each phase,
    not that every scheduling decision was right. Drafts near max_tokens are
    legitimately shorter, so the check looks at which length dominates in each phase.
    """
    def counts(resps):
        c = {}
        for r in resps:
            for d in (r.spec_metrics or {}).get("per_step_drafted") or []:
                c[d] = c.get(d, 0) + 1
        return c
    lo, hi = counts(low_resps), counts(high_resps)
    (lpeak, lshare), (hpeak, hshare) = light_load, heavy_load
    def pct(share):
        return "?" if share is None else f"{round(100 * share)}%"
    evidence = (f"light load: peak {lpeak} running, {pct(lshare)} of samples at or above {switch_at}, "
                f"drafts per step {lo}; heavy load: peak {hpeak} running, {pct(hshare)} of samples "
                f"at or above {switch_at}, drafts per step {hi}")
    if lpeak is None or hpeak is None:
        return [Result(case_id, "k_tiers", NOT_EXERCISED, "could not read the load from /metrics; " + evidence)]
    if not lo or not hi:
        return [Result(case_id, "k_tiers", NOT_EXERCISED, "no per-step drafts in the metrics; " + evidence)]
    lo_mode, hi_mode = max(lo, key=lo.get), max(hi, key=hi.get)
    if lpeak > (light_concurrency or 0) and light_concurrency is not None:
        return [Result(case_id, "k_tiers", NOT_EXERCISED,
                       f"more requests ran ({lpeak}) than the client sent ({light_concurrency}): another "
                       "client was using the server, so the light phase proves nothing; " + evidence)]
    if lo_mode != low_k:
        if light_concurrency is not None and light_concurrency < switch_at:
            return [Result(case_id, "k_tiers", FAILED,
                           f"the client sent at most {light_concurrency} request(s) at a time, so no step "
                           f"could schedule {switch_at} and every step should draft {low_k}, but most "
                           f"drafted {lo_mode}; " + evidence)]
        return [Result(case_id, "k_tiers", NOT_EXERCISED,
                       f"lead, not a finding: light load drafted mostly {lo_mode}, not {low_k}, and the "
                       "number of requests per step is not known; " + evidence)]
    if hpeak < switch_at:
        return [Result(case_id, "k_tiers", NOT_EXERCISED,
                       "the heavy phase never reached the switch point; " + evidence)]
    if hi_mode != high_k:
        return [Result(case_id, "k_tiers", NOT_EXERCISED,
                       f"lead, not a finding: heavy load drafted mostly {hi_mode}, not {high_k}, but nothing "
                       "here shows how many requests each step scheduled; needs scheduler-level evidence; "
                       + evidence)]
    return [Result(case_id, "k_tiers", PASSED,
                   f"both draft lengths used as the table predicts: mostly {low_k} at light load, mostly "
                   f"{high_k} at heavy load (not proof that every scheduling decision was right); " + evidence)]
