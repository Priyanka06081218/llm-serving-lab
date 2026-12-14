"""A CPU stand-in for vLLM's chat endpoint, for testing the checker. Not vLLM.

It follows the rules the checks encode (vLLM b0632a4): tokens arrive in steps of
up to 3, as with speculative decoding; a stop token or EOS ends the request and is
the last token id; tokens after a stop inside a step are trimmed; min_tokens masks
stop tokens; stop strings are cut from the text (or kept at the end), and tokens
after the one completing them are dropped; usage counts the returned token ids.

Each entry in BUGS breaks exactly one of those rules, so a test can show that the
matching check fails. Start one with FakeServer(bugs={"name"}).
"""
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

EOS = 1
FILLER = 900  # used instead of a stop token while min_tokens masks it

BUGS = {
    "overshoot_max_tokens", "ignore_stop_token", "token_after_stop_token",
    "stop_string_left_in_text", "text_after_stop_string", "usage_off_by_one",
    "no_done", "content_after_finish", "double_finish", "metrics_missing_on_stop_string",
    "metrics_accepted_gt_drafted", "min_tokens_ignored", "accept_invalid_min_tokens",
    "no_usage_event", "never_switch_k", "always_low_k",
}

FAKE_HEADER = "X-Spec-Contracts-Fake"  # run.py marks any answer carrying it as synthetic


PIECE_BASE = 5000  # tokens from here are 3-letter fragments with no space


def word(tok):
    """Each token is a space plus a unique five-letter word, e.g. 100 -> ' waadw'.

    Tokens from PIECE_BASE up are 3-letter fragments with no space ('aaa', 'aab', ...),
    so a stop string can span tokens or end inside one, as with real tokenizers.
    """
    if tok == EOS:
        return ""
    if tok >= PIECE_BASE:
        n, letters = tok - PIECE_BASE, ""
        for _ in range(3):
            n, r = divmod(n, 26)
            letters = chr(97 + r) + letters
        return letters
    letters = ""
    for _ in range(4):
        tok, r = divmod(tok, 26)
        letters = chr(97 + r) + letters
    return " w" + letters


def script(prompt, choice_index):
    """The tokens the 'model' wants to generate for a prompt."""
    if "single word" in prompt:
        return [100, 101, EOS]
    if "pieces" in prompt:
        return list(range(PIECE_BASE, PIECE_BASE + 200)) + [EOS]
    start = 100 + 7 * choice_index
    return list(range(start, start + 220)) + [EOS]


class Engine:
    def __init__(self, bugs, max_k=3, heavy_at=4):
        unknown = set(bugs) - BUGS
        assert not unknown, f"unknown bugs {unknown}"
        self.bugs, self.max_k, self.heavy_at = set(bugs), max_k, heavy_at
        self.active, self.lock = 0, threading.Lock()

    def current_k(self):
        """Dynamic SD in miniature: fewer drafts per step when many requests run."""
        with self.lock:
            if "always_low_k" in self.bugs:
                return 1
            if self.active >= self.heavy_at and "never_switch_k" not in self.bugs:
                return 1
            return max(self.max_k, 1)

    def generate(self, req, choice_index):
        """Emit tokens k per step and apply the stop rules; return what vLLM would."""
        b = self.bugs
        wanted = iter(script(req["messages"][-1]["content"], choice_index))
        max_tokens = req.get("max_tokens", 16)
        min_tokens = req.get("min_tokens") or 0
        stop_ids = set(req.get("stop_token_ids") or [])
        stops = req.get("stop") or []
        stops = [stops] if isinstance(stops, str) else stops
        keep = bool(req.get("include_stop_str_in_output"))
        limit = max_tokens + (2 if "overshoot_max_tokens" in b else 0)
        toks, finish, stop_reason, steps = [], None, None, []
        while finish is None:
            # One step: up to k tokens, with stop tokens masked below min_tokens.
            k = self.current_k()
            time.sleep(0.002)
            step = []
            for _ in range(k):
                t = next(wanted, EOS)
                masked = len(toks) + len(step) + 1 < min_tokens and "min_tokens_ignored" not in b
                if masked and (t == EOS or t in stop_ids):
                    t = FILLER
                step.append(t)
            # Append one by one and trim the rest of the step at the first stop.
            kept = []
            for t in step:
                kept.append(t)
                if t == EOS:
                    finish = "stop"
                elif t in stop_ids and "ignore_stop_token" not in b:
                    finish, stop_reason = "stop", t
                elif len(toks) + len(kept) >= limit:
                    finish = "length"
                if finish:
                    break
            if stop_reason is not None and "token_after_stop_token" in b:
                kept.append(123456)
            toks += kept
            steps.append((len(kept), k))
            # Stop strings are matched on the text once min_tokens tokens exist.
            if stops and len(toks) > min_tokens:
                text = "".join(word(t) for t in toks)
                hits = [(text.find(s), s) for s in stops if text.find(s) != -1]
                if hits:
                    at, s = min(hits)
                    end_char, acc = at + len(s), 0
                    for i, t in enumerate(toks):
                        acc += len(word(t))
                        if acc >= end_char:
                            toks = toks[:i + 1]  # drop tokens after the completing one
                            break
                    finish, stop_reason = "stop", s
        # The text: EOS never shows; a stop token shows only with include_stop_str_in_output.
        text = "".join(word(t) for t in toks if t != EOS and not (t == stop_reason and not keep))
        if isinstance(stop_reason, str):
            at = text.find(stop_reason)
            if "text_after_stop_string" in b:
                text += " word999"
            elif keep:
                text = text[:at + len(stop_reason)]
            elif "stop_string_left_in_text" not in b:
                text = text[:at]
        return toks, text, finish, stop_reason, steps

    def respond(self, req):
        b = self.bugs
        if (req.get("min_tokens") or 0) > req.get("max_tokens", 16) \
                and "accept_invalid_min_tokens" not in b:
            return 400, {"error": {"message": "min_tokens must be less than or equal to max_tokens"}}
        with self.lock:
            self.active += 1
        try:
            n = req.get("n", 1)
            outs = [self.generate(req, i) for i in range(n)]
        finally:
            with self.lock:
                self.active -= 1
        choices = []
        for i, (toks, text, finish, stop_reason, steps) in enumerate(outs):
            choices.append({"index": i, "message": {"role": "assistant", "content": text},
                            "token_ids": toks, "finish_reason": finish, "stop_reason": stop_reason})
        completion = sum(len(o[0]) for o in outs) + (1 if "usage_off_by_one" in b else 0)
        body = {"choices": choices,
                "usage": {"prompt_tokens": 12, "completion_tokens": completion,
                          "total_tokens": 12 + completion}}
        if n == 1 and self.max_k > 0:
            steps = outs[0][4]
            drafted = [k for _, k in steps]
            accepted = [min(max(kept - 1, 0), k) for kept, k in steps]
            if "metrics_accepted_gt_drafted" in b and accepted:
                accepted[0] = drafted[0] + 1
            hist = [0] * (self.max_k + 2)
            for a in accepted:
                hist[min(a, len(hist) - 1)] += 1
            spec = {"mean_acceptance_length": 1.0, "draft_acceptance_rate": 0.0,
                    "acceptance_histogram": hist, "num_spec_steps": len(steps),
                    "num_accepted_draft_tokens": sum(accepted), "num_draft_tokens": sum(drafted),
                    "num_spec_tokens": self.max_k, "num_verified_draft_tokens": sum(drafted),
                    "per_step_accepted": accepted, "per_step_drafted": drafted,
                    "per_step_verified": list(drafted)}
            if not ("metrics_missing_on_stop_string" in b and isinstance(outs[0][3], str)):
                body["metrics"] = {"speculative_decoding": spec}
        return 200, body

    def stream(self, req):
        status, body = self.respond(req)
        if status != 200:
            return status, json.dumps(body)
        b, lines = self.bugs, []
        ev = lambda obj: lines.append("data: " + json.dumps(obj))  # noqa: E731
        for ch in body["choices"]:
            i = ch["index"]
            ev({"choices": [{"index": i, "delta": {"role": "assistant", "content": ""}}]})
            toks, text = ch["token_ids"], ch["message"]["content"]
            # Token ids arrive in steps of 3; the text comes with the finishing event,
            # as vLLM holds text back while it might still be part of a stop string.
            for j in range(0, len(toks), 3):
                ev({"choices": [{"index": i, "delta": {"content": ""}, "token_ids": toks[j:j + 3]}]})
            ev({"choices": [{"index": i, "delta": {"content": text},
                             "finish_reason": ch["finish_reason"], "stop_reason": ch["stop_reason"]}]})
            if "double_finish" in b:
                ev({"choices": [{"index": i, "delta": {}, "finish_reason": ch["finish_reason"]}]})
            if "content_after_finish" in b:
                ev({"choices": [{"index": i, "delta": {"content": " late"}}]})
        final = {"choices": []}
        if (req.get("stream_options") or {}).get("include_usage") and "no_usage_event" not in b:
            final["usage"] = body["usage"]
        if "metrics" in body:
            final["metrics"] = body["metrics"]
        ev(final)
        if "no_done" not in b:
            lines.append("data: [DONE]")
        return 200, "\n\n".join(lines) + "\n\n"


class FakeServer:
    """Serves Engine on a free localhost port in a background thread."""

    def __init__(self, bugs=(), max_k=3, heavy_at=4, port=0):
        engine = Engine(bugs, max_k, heavy_at)

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                with engine.lock:
                    running = engine.active
                text = f'vllm:num_requests_running{{model_name="fake"}} {running}.0\n'
                data = text.encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/plain")
                self.send_header(FAKE_HEADER, "1")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_POST(self):
                req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if req.get("stream"):
                    status, text = engine.stream(req)
                    ctype = "text/event-stream" if status == 200 else "application/json"
                else:
                    status, obj = engine.respond(req)
                    text, ctype = json.dumps(obj), "application/json"
                data = text.encode()
                self.send_response(status)
                self.send_header("Content-Type", ctype)
                self.send_header(FAKE_HEADER, "1")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


def main(argv):
    """Stand in for `vllm serve` in a dry run of gpu_run.sh: same arguments, fake answers.

    Reads --port and --speculative-config (num_speculative_tokens, and the switch point
    from num_speculative_tokens_per_batch_size); everything else is ignored. Bug switches
    come from SPEC_CONTRACTS_FAKE_BUGS, comma-separated.
    """
    port, spec = 8000, None
    for i, a in enumerate(argv):
        if a == "--port":
            port = int(argv[i + 1])
        if a == "--speculative-config":
            spec = json.loads(argv[i + 1])
    max_k = (spec or {}).get("num_speculative_tokens", 0)
    table = (spec or {}).get("num_speculative_tokens_per_batch_size")
    heavy_at = table[1][0] if table and len(table) > 1 else 10 ** 6
    import os
    bugs = set(filter(None, os.environ.get("SPEC_CONTRACTS_FAKE_BUGS", "").split(",")))
    srv = FakeServer(bugs=bugs, max_k=max_k, heavy_at=heavy_at, port=port)
    print(f"fake vLLM on {srv.url}, max K {max_k}, switching at {heavy_at}", flush=True)
    threading.Event().wait()


if __name__ == "__main__":
    import sys
    main(sys.argv[1:])
