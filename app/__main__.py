from __future__ import annotations

import argparse
import threading
import time
import webbrowser

import uvicorn

from app.config import HOST, PORT


def _open_browser_soon(url: str) -> None:
    time.sleep(1.2)
    try:
        webbrowser.open(url)
    except Exception:
        pass


def main() -> None:
    parser = argparse.ArgumentParser(description="ViDub — Local English-to-Vietnamese Video Dubbing Web App")
    parser.add_argument("--host", default=HOST, help=f"Bind host (default: {HOST})")
    parser.add_argument("--port", type=int, default=PORT, help=f"Bind port (default: {PORT})")
    parser.add_argument("--no-browser", action="store_true", help="Do not open browser automatically")
    args = parser.parse_args()

    url = f"http://{args.host}:{args.port}"
    print(f"\n  ViDub đang chạy tại: {url}\n  Nhấn Ctrl+C để dừng.\n")

    if not args.no_browser:
        threading.Thread(target=_open_browser_soon, args=(url,), daemon=True).start()

    uvicorn.run("app.main:app", host=args.host, port=args.port, reload=False)


if __name__ == "__main__":
    main()
