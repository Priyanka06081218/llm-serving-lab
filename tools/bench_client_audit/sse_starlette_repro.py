"""Real-library reproduction: a chat-completions server streaming through
sse-starlette's EventSourceResponse with default settings (as Xinference does),
read by vLLM's unchanged benchmark client from current main."""
import asyncio, json, threading
import aiohttp, uvicorn
from fastapi import FastAPI
from sse_starlette.sse import EventSourceResponse
from harness import erf  # vLLM's endpoint_request_func.py, loaded unchanged

app = FastAPI()
GAPS = [0.05, 0.05, 0.0, 0.0, 0.0, 0.05, 0.05, 0.05, 0.05]  # tokens 3-6 back to back

@app.post("/v1/chat/completions")
async def chat(body: dict):
    async def events():
        await asyncio.sleep(0.2)
        yield json.dumps({"choices": [{"index": 0, "delta": {"content": "t0"}}]})
        for i, g in enumerate(GAPS):
            await asyncio.sleep(g)
            yield json.dumps({"choices": [{"index": 0, "delta": {"content": f" t{i+1}"}}]})
        await asyncio.sleep(0.1)
        yield json.dumps({"choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": 10, "total_tokens": 15}})
        yield "[DONE]"
    return EventSourceResponse(events())  # library defaults, like Xinference

def serve():
    uvicorn.run(app, host="127.0.0.1", port=18090, log_level="error")

async def main():
    threading.Thread(target=serve, daemon=True).start()
    await asyncio.sleep(1.5)
    async with aiohttp.ClientSession() as s:
        raw = await (await s.post("http://127.0.0.1:18090/v1/chat/completions", json={})).read()
    print("wire format of the first event:", repr(raw[:60]))
    inp = erf.RequestFuncInput(prompt="hi", api_url="http://127.0.0.1:18090/v1/chat/completions",
                               prompt_len=5, output_len=64, model="fake")
    for trial in range(3):
        async with aiohttp.ClientSession() as s:
            o = await erf.async_request_openai_chat_completions(inp, s)
        print(f"trial {trial}: success={o.success} text={o.generated_text!r} "
              f"token_events={1+len(o.itl)} output_tokens={o.output_tokens} latency={o.latency:.3f}s "
              f"(true: 10 tokens, ~0.50 s)")
asyncio.run(main())
