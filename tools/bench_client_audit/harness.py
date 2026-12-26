"""Audit #2: check vLLM's benchmark client against a server whose timing we control.

The fake server below follows a script for every request: how long to wait,
what each streamed event contains, and how it is written on the wire. Because
we wrote the script, we know the true TTFT, ITL, end-to-end latency and token
count in advance. The client code is vLLM's own endpoint_request_func.py from
current main, loaded unchanged.
"""

import asyncio
import importlib.util
import json
import sys

import aiohttp
from aiohttp import web

import os

# Path to vllm/benchmarks/lib/endpoint_request_func.py in the vLLM checkout under test.
VLLM = os.environ.get("ERF_PATH")
if not VLLM:
    sys.exit("Set ERF_PATH to vllm/benchmarks/lib/endpoint_request_func.py of the vLLM checkout to test.")
spec = importlib.util.spec_from_file_location("endpoint_request_func", VLLM)
erf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(erf)

PORT = 18080
SCRIPTS = {}  # scenario name -> list of (delay_s, payload_or_raw)


def sse(obj, style):
    """Serialise one SSE message in a given wire style."""
    body = obj if isinstance(obj, str) else json.dumps(obj)
    if style == "standard":
        return f"data: {body}\n\n"
    if style == "no_space":  # allowed by the SSE spec
        return f"data:{body}\n\n"
    if style == "crlf":  # CRLF line endings, allowed by the SSE spec
        return f"data: {body}\r\n\r\n"
    if style == "with_id":  # id field before data, allowed by the SSE spec
        return f"id: 1\ndata: {body}\n\n"
    if style == "with_event":  # event field before data, allowed by the SSE spec
        return f"event: message\ndata: {body}\n\n"
    raise ValueError(style)


async def handle(request):
    scenario = request.match_info["scenario"]
    endpoint = request.match_info["endpoint"]
    script, style = SCRIPTS[scenario]
    resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
    await resp.prepare(request)
    for delay, item in script:
        await asyncio.sleep(delay)
        if item == "[DONE]" or (isinstance(item, str) and item.startswith(":")):
            raw = item + "\n\n" if item.startswith(":") else sse("[DONE]", style)
        else:
            raw = sse(to_endpoint(item, endpoint), style)
        await resp.write(raw.encode())
    await resp.write_eof()
    return resp


def to_endpoint(item, endpoint):
    """Turn a neutral event description into a completions or chat chunk."""
    kind = item["kind"]
    if kind == "usage":
        return {"choices": [], "usage": {"prompt_tokens": 5,
                "completion_tokens": item["n"], "total_tokens": 5 + item["n"]}}
    if kind == "role":  # chat only: the opening metadata chunk
        return {"choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}}]}
    text = item["text"]
    if endpoint == "completions":
        return {"choices": [{"index": 0, "text": text, "finish_reason": None}]}
    return {"choices": [{"index": 0, "delta": {"content": text}, "finish_reason": None}]}


async def run_one(endpoint, scenario):
    path = "completions" if endpoint == "completions" else "chat/completions"
    inp = erf.RequestFuncInput(
        prompt="hi", api_url=f"http://127.0.0.1:{PORT}/{scenario}/{endpoint}/v1/{path}",
        prompt_len=5, output_len=64, model="fake")
    fn = (erf.async_request_openai_completions if endpoint == "completions"
          else erf.async_request_openai_chat_completions)
    async with aiohttp.ClientSession() as s:
        return await fn(inp, s)


async def start_server():
    app = web.Application()
    app.router.add_post("/{scenario}/{endpoint}/v1/{tail:.*}", handle)
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", PORT).start()
    return runner


def summary(out):
    tpot = erf_tpot(out)
    return dict(success=out.success, ttft=round(out.ttft, 3), latency=round(out.latency, 3),
                n_itl=len(out.itl), itl=[round(x, 3) for x in out.itl],
                output_tokens=out.output_tokens, text=out.generated_text,
                tpot=None if tpot is None else round(tpot, 4),
                error=(out.error or "")[-160:].replace("\n", " | "))


def erf_tpot(out):
    # Same formula as vllm/benchmarks/lib/utils.py compute_tpot.
    n = out.output_tokens
    return None if n <= 1 else (out.latency - out.ttft) / (n - 1)
