#!/usr/bin/env python3
"""Simple local LAN HTTP server for transferring a Qwen4 iOS pack into TensorFoldQwen4.app."""
from __future__ import annotations

import argparse
import functools
import http.server
import json
import os
from pathlib import Path
import socket
import urllib.parse


def detect_lan_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("1.1.1.1", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


class PackHandler(http.server.BaseHTTPRequestHandler):
    def __init__(self, *args, pack_dir: Path, model_name: str, **kwargs):
        self.pack_dir = pack_dir
        self.model_name = model_name
        super().__init__(*args, **kwargs)

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == "/manifest.json":
            files = []
            for p in sorted(self.pack_dir.iterdir()):
                if p.is_file() and not p.name.startswith("."):
                    files.append({"name": p.name, "size": p.stat().st_size})
            payload = json.dumps({"model_name": self.model_name, "files": files}, indent=2).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return

        if parsed.path.startswith("/files/"):
            rel = urllib.parse.unquote(parsed.path[len("/files/"):])
            if "/" in rel or "\\" in rel or rel in ("", ".", ".."):
                self.send_error(400, "Invalid file name")
                return
            target = self.pack_dir / rel
            if not target.is_file():
                self.send_error(404, "Not found")
                return
            size = target.stat().st_size
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(size))
            self.end_headers()
            with target.open("rb") as f:
                while True:
                    chunk = f.read(4 * 1024 * 1024)
                    if not chunk:
                        break
                    self.wfile.write(chunk)
            return

        self.send_error(404, "Use /manifest.json or /files/<name>")


def main() -> None:
    ap = argparse.ArgumentParser(description="Serve a Qwen4 iOS model pack over LAN HTTP")
    ap.add_argument("pack_dir", type=Path, help="Directory containing the Qwen4 iOS pack")
    ap.add_argument("--name", default="", help="Model folder name inside the iOS app (default: pack_dir basename)")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()

    pack_dir = args.pack_dir.resolve()
    if not (pack_dir / "config.json").is_file():
        raise SystemExit(f"Not a model pack directory (missing config.json): {pack_dir}")
    model_name = args.name or pack_dir.name
    lan_ip = detect_lan_ip()
    handler = functools.partial(PackHandler, pack_dir=pack_dir, model_name=model_name)
    server = http.server.ThreadingHTTPServer((args.host, args.port), handler)
    print(f"Serving {model_name} from {pack_dir}")
    print(f"Enter in TensorFoldQwen4 iOS app -> Models -> LAN URL: http://{lan_ip}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
