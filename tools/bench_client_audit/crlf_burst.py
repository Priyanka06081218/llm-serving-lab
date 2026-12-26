import asyncio
from harness import SCRIPTS, run_one, start_server, summary
def tok(t): return {"kind": "tok", "text": t}
async def main():
    runner = await start_server()
    try:
        for style in ("standard", "crlf"):
            # 10 tokens: first at 0.2 s, then 9 more; tokens 3-6 are sent back to back
            gaps = [0.05, 0.05, 0.0, 0.0, 0.0, 0.05, 0.05, 0.05, 0.05]
            script = [(0.2, tok("t0"))] + [(g, tok(f" t{i+1}")) for i, g in enumerate(gaps)]
            script += [(0.1, {"kind": "usage", "n": 10}), (0.1, "[DONE]")]
            SCRIPTS["burst-" + style] = (script, style)
            g = summary(await run_one("chat", "burst-" + style))
            print(f"{style:9s} success={g['success']} text={g['text']!r} itl_events={g['n_itl']} "
                  f"output_tokens={g['output_tokens']} latency={g['latency']}")
    finally:
        await runner.cleanup()
asyncio.run(main())
