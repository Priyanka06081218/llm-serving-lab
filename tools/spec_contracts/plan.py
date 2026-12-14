"""What the contract run sends, in two phases per server.

Phase 1, baseline: a few greedy requests with no stop conditions. Phase 2 picks
every stop condition from what the model actually generated there, so the run
does not depend on the model obeying an instruction such as "count to 60":

  stop token   a token id whose first appearance is at position 15 or later
  stop string  a whole word whose first appearance starts after character 60
  min_tokens   the short prompt's baseline length L, plus 8 (it ended by itself at L)
  EOS ids      the last token of any baseline answer that ended with 'stop'
               and no stop_reason

If a candidate cannot be found, the contract is reported NOT_EXERCISED; nothing
is guessed. Every request asks for token ids, and Qwen3's thinking mode is off.
"""
import re

LONG_PROMPTS = {
    "bicycle": "Write a detailed paragraph about the history of the bicycle.",
    "animals": "List twenty different animals and one fact about each.",
}
SHORT_PROMPT = "Answer with a single word: what colour is the sky on a clear day?"

STOP_TOKEN_MIN_POS = 15
STOP_STRING_MIN_CHAR = 60
MIN_TOKENS_EXTRA = 8


def body(model, prompt, **kw):
    req = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": 160,
        "return_token_ids": True,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req.update(kw)
    return req


def baseline_cases(model):
    cases = [{"case_id": f"baseline_{k}", "kind": "baseline", "payload": body(model, p)}
             for k, p in LONG_PROMPTS.items()]
    cases.append({"case_id": "baseline_short", "kind": "baseline",
                  "payload": body(model, SHORT_PROMPT, max_tokens=64)})
    return cases


def derive(baseline):
    """Pick stop conditions from baseline responses: {case_id: Response}."""
    out = {"eos_ids": set(), "stop_token": None, "stop_string": None, "short_len": None,
           "source": {}}
    for cid, resp in baseline.items():
        for c in resp.choices:
            if c.finish_reason == "stop" and c.stop_reason is None and c.token_ids:
                out["eos_ids"].add(c.token_ids[-1])
    long_ids = [cid for cid in baseline if cid != "baseline_short"]
    for cid in long_ids:
        c = baseline[cid].choices[0] if baseline[cid].choices else None
        if not c or not c.token_ids:
            continue
        if out["stop_token"] is None:
            seen = set()
            for pos, tok in enumerate(c.token_ids):
                if pos >= STOP_TOKEN_MIN_POS and tok not in seen and tok not in out["eos_ids"]:
                    out["stop_token"] = tok
                    out["source"]["stop_token"] = f"{cid} position {pos}"
                    break
                seen.add(tok)
        if out["stop_string"] is None:
            for m in re.finditer(r"[A-Za-z]{5,}", c.text):
                word = m.group(0)
                if m.start() >= STOP_STRING_MIN_CHAR and c.text.find(word) == m.start():
                    out["stop_string"] = word
                    out["source"]["stop_string"] = f"{cid} character {m.start()}"
                    break
    short = baseline.get("baseline_short")
    if short and short.choices and short.choices[0].finish_reason == "stop" \
            and short.choices[0].token_ids:
        out["short_len"] = len(short.choices[0].token_ids)
    return out


def contract_cases(model, d):
    """Phase 2 requests. Each case says which checks apply and with what context."""
    cases = []
    long_prompt = LONG_PROMPTS["bicycle"]
    for limit in (7, 23, 64):
        cases.append({"case_id": f"max_tokens_{limit}", "checks": ["max_tokens", "usage"],
                      "payload": body(model, long_prompt, max_tokens=limit)})
    cases.append({"case_id": "max_tokens_23_stream", "checks": ["max_tokens", "usage"],
                  "payload": body(model, long_prompt, max_tokens=23, stream=True)})
    if d["stop_token"] is not None:
        for stream in (False, True):
            cases.append({"case_id": "stop_token" + ("_stream" if stream else ""),
                          "checks": ["stop_token", "max_tokens", "usage"],
                          "payload": body(model, LONG_PROMPTS["bicycle"] if "bicycle" in d["source"]["stop_token"]
                                          else LONG_PROMPTS["animals"],
                                          stop_token_ids=[d["stop_token"]], stream=stream)})
    else:
        cases.append({"case_id": "stop_token", "not_exercised": "no stop-token candidate in the baseline"})
    if d["stop_string"] is not None:
        src = LONG_PROMPTS["bicycle"] if "bicycle" in d["source"]["stop_string"] else LONG_PROMPTS["animals"]
        for keep in (False, True):
            for stream in (False, True):
                cases.append({"case_id": f"stop_string_{'keep' if keep else 'cut'}" + ("_stream" if stream else ""),
                              "checks": ["stop_string", "usage"],
                              "payload": body(model, src, stop=[d["stop_string"]],
                                              include_stop_str_in_output=keep, stream=stream)})
    else:
        cases.append({"case_id": "stop_string", "not_exercised": "no stop-string candidate in the baseline"})
    if d["short_len"] is not None:
        m = d["short_len"] + MIN_TOKENS_EXTRA
        for stream in (False, True):
            cases.append({"case_id": "min_tokens" + ("_stream" if stream else ""),
                          "checks": ["min_tokens", "max_tokens", "usage"],
                          "baseline_len": d["short_len"],
                          "payload": body(model, SHORT_PROMPT, min_tokens=m, max_tokens=m + 32,
                                          stream=stream)})
    else:
        cases.append({"case_id": "min_tokens", "not_exercised": "the short prompt did not end by itself"})
    cases.append({"case_id": "min_tokens_invalid", "checks": ["rejected"],
                  "payload": body(model, SHORT_PROMPT, min_tokens=10, max_tokens=5)})
    n_kw = dict(n=3, temperature=0.8, seed=7, max_tokens=40)
    if d["stop_string"] is not None:
        n_kw["stop"] = [d["stop_string"]]
    for stream in (False, True):
        cases.append({"case_id": "n3" + ("_stream" if stream else ""),
                      "checks": ["choices", "max_tokens", "stop_string", "usage"],
                      "payload": body(model, LONG_PROMPTS["animals"], stream=stream, **n_kw)})
    for c in cases:
        p = c.get("payload")
        if p and p.get("stream"):
            p["stream_options"] = {"include_usage": True}
    return cases


def k_tier_cases(model, light=3, heavy=16, max_tokens=200):
    """Dynamic SD diagnostic: one request at a time, then `heavy` at once."""
    def one(i, group):
        return {"case_id": f"k_{group}_{i}", "checks": ["usage"],
                "payload": body(model, LONG_PROMPTS["animals"], max_tokens=max_tokens)}
    return [one(i, "light") for i in range(light)], [one(i, "heavy") for i in range(heavy)]
