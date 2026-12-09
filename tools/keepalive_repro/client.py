"""Same aiohttp connector settings as vllm bench serve 0.33.0 (serve.py lines 857-871).
Sends bursts of requests, then waits close to the server's keep-alive limit, many times."""
import asyncio, random, sys, collections
import aiohttp

async def main(port, cycles, burst, gap_lo, gap_hi):
    connector = aiohttp.TCPConnector(limit=0, limit_per_host=0, ttl_dns_cache=300, use_dns_cache=True,
                                     keepalive_timeout=60, enable_cleanup_closed=True, force_close=False)
    errors = collections.Counter(); ok = 0
    async with aiohttp.ClientSession(connector=connector, timeout=aiohttp.ClientTimeout(total=60)) as s:
        async def one():
            nonlocal ok
            try:
                async with s.post(f"http://127.0.0.1:{port}/v1/chat/completions", json={"x": 1}) as r:
                    await r.read(); ok += 1
            except Exception as e:
                errors[f"{type(e).__module__}.{type(e).__name__}: {e}"[:110]] += 1
        for _ in range(cycles):
            await asyncio.gather(*(one() for _ in range(burst)))
            await asyncio.sleep(random.uniform(gap_lo, gap_hi))
    print(f"ok {ok}, failed {sum(errors.values())}")
    for k, v in errors.items():
        print(f"  {v} x {k}")

asyncio.run(main(int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5])))
