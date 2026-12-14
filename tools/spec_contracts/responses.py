"""Turn a vLLM chat-completions response, JSON or streamed, into one shape for the checks.

Streaming is parsed strictly. Instead of skipping odd events, the parser writes
each protocol problem into stream_errors, so check_stream_protocol can fail on it:
  - a non-empty line that is not "data: ..."
  - an event that is not valid JSON
  - no final "data: [DONE]", or events after it
  - more text or tokens for a choice after its finish_reason
  - a choice with no finish_reason, or two
  - no usage event when stream_options.include_usage was requested
"""
import json
from dataclasses import dataclass, field


@dataclass
class Choice:
    index: int
    text: str = ""
    token_ids: list | None = None
    finish_reason: str | None = None
    stop_reason: object = None


@dataclass
class Response:
    http_status: int
    choices: list = field(default_factory=list)
    usage: dict | None = None
    spec_metrics: dict | None = None
    streamed: bool = False
    stream_errors: list = field(default_factory=list)
    error_text: str = ""
    raw: str = ""
    synthetic: bool = False  # True when the answer came from fake_server.py


def from_json(status, body):
    """Non-streaming response (or an error body)."""
    resp = Response(http_status=status, raw=body)
    if status != 200:
        resp.error_text = body
        return resp
    data = json.loads(body)
    for ch in data.get("choices", []):
        msg = ch.get("message") or {}
        resp.choices.append(Choice(
            index=ch.get("index", 0),
            text=msg.get("content") or "",
            token_ids=ch.get("token_ids"),
            finish_reason=ch.get("finish_reason"),
            stop_reason=ch.get("stop_reason"),
        ))
    resp.usage = data.get("usage")
    resp.spec_metrics = (data.get("metrics") or {}).get("speculative_decoding")
    return resp


def from_sse(status, body, expect_usage):
    """Streaming response: assemble each choice from its deltas, recording protocol problems."""
    resp = Response(http_status=status, streamed=True, raw=body)
    if status != 200:
        resp.error_text = body
        return resp
    errs = resp.stream_errors
    choices = {}
    finished = {}
    usage_events = 0
    done = False
    for line in body.splitlines():
        line = line.strip()
        if not line:
            continue
        if not line.startswith("data:"):
            errs.append(f"line is not an SSE data line: {line[:60]!r}")
            continue
        payload = line[len("data:"):].strip()
        if done:
            errs.append("event after [DONE]")
            continue
        if payload == "[DONE]":
            done = True
            continue
        try:
            event = json.loads(payload)
        except json.JSONDecodeError:
            errs.append(f"event is not JSON: {payload[:60]!r}")
            continue
        if event.get("usage"):
            usage_events += 1
            resp.usage = event["usage"]
        metrics = event.get("metrics") or {}
        if metrics.get("speculative_decoding") is not None:
            resp.spec_metrics = metrics["speculative_decoding"]
        for ch in event.get("choices") or []:
            i = ch.get("index", 0)
            c = choices.setdefault(i, Choice(index=i, token_ids=[]))
            delta = ch.get("delta") or {}
            text = delta.get("content") or ""
            toks = ch.get("token_ids") or []
            if finished.get(i) and (text or toks):
                errs.append(f"choice {i}: content after its finish_reason")
            c.text += text
            c.token_ids.extend(toks)
            if ch.get("finish_reason") is not None:
                if finished.get(i):
                    errs.append(f"choice {i}: finish_reason sent twice")
                finished[i] = True
                c.finish_reason = ch["finish_reason"]
                c.stop_reason = ch.get("stop_reason")
    if not done:
        errs.append("stream ended without data: [DONE]")
    for i, c in choices.items():
        if not finished.get(i):
            errs.append(f"choice {i}: no finish_reason")
    if expect_usage and usage_events == 0:
        errs.append("stream_options.include_usage was set but no usage event arrived")
    if usage_events > 1:
        errs.append(f"{usage_events} usage events, expected one")
    resp.choices = [choices[i] for i in sorted(choices)]
    return resp
