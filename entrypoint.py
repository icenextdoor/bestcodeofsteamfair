"""
Railway-safe entrypoint.
Reads PORT from the environment in pure Python — no shell expansion needed.
"""
import os
import uvicorn

if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8080"))
    print(f"Starting uvicorn on 0.0.0.0:{port}", flush=True)
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=port,
        workers=1,
        log_level="info",
    )
