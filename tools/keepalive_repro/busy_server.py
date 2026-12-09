"""Same as server.py, but the event loop is kept busy in short blocking slices, the way a server
streaming many tokens is busy. That makes the server slower to notice a new request on an old connection."""
import asyncio, random, sys, time
import uvicorn

async def busy():
    while True:
        time.sleep(0.02)          # block the loop for 20 ms
        await asyncio.sleep(0.005)

started = False
async def app(scope, receive, send):
    global started
    if scope["type"] == "lifespan":
        while True:
            m = await receive()
            if m["type"] == "lifespan.startup":
                asyncio.get_running_loop().create_task(busy()); await send({"type": "lifespan.startup.complete"})
            elif m["type"] == "lifespan.shutdown":
                await send({"type": "lifespan.shutdown.complete"}); return
    while (await receive()).get("more_body"):
        pass
    await asyncio.sleep(random.uniform(0.05, 0.3))
    await send({"type": "http.response.start", "status": 200, "headers": [(b"content-type", b"application/json")]})
    await send({"type": "http.response.body", "body": b'{"ok": true}'})

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=int(sys.argv[1]), timeout_keep_alive=int(sys.argv[2]), log_level="error")
