#!/usr/bin/env python3
"""
Zero-dependency local UI + reverse proxy server for the QNX Decision Inference
Demo Console (`scripts/demo_console.html`).

Serves the glassmorphic UI on http://127.0.0.1:<port>/ and proxies /v1/* and
/health requests to the live QNX OS 8.0 `ladecided --serve-http` instance
(avoiding browser CORS issues during live demos).

Usage:
  python3 scripts/demo_ui_server.py --port 3000 --upstream http://127.0.0.1:18081
"""

import argparse
import http.server
import json
import socketserver
import urllib.error
import urllib.request
from pathlib import Path

UI_HTML_PATH = Path(__file__).resolve().parent / "demo_console.html"


class ReusableTCPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def make_handler(upstream: str):
    upstream_base = upstream.rstrip("/")

    class DemoHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args) -> None:
            # Keep terminal output clean during screen recordings
            pass

        def _send_json(self, code: int, payload: bytes) -> None:
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def _proxy(self, method: str) -> None:
            target = f"{upstream_base}{self.path}"
            length = int(self.headers.get("Content-Length", "0") or "0")
            body = self.rfile.read(length) if length > 0 else None
            headers = {}
            if body is not None:
                headers["Content-Type"] = self.headers.get("Content-Type", "application/json")
            req = urllib.request.Request(target, data=body, headers=headers, method=method)
            try:
                with urllib.request.urlopen(req, timeout=120) as resp:
                    data = resp.read()
                    self._send_json(resp.status, data)
            except urllib.error.HTTPError as err:
                data = err.read()
                if not data:
                    data = json.dumps({"ok": False, "error": f"HTTP_{err.code}", "detail": str(err)}).encode()
                self._send_json(err.code, data)
            except Exception as exc:
                err_payload = json.dumps(
                    {
                        "ok": False,
                        "abstained": True,
                        "error": "UPSTREAM_UNREACHABLE",
                        "detail": f"Cannot reach QNX ladecided at {upstream_base}: {exc}",
                    }
                ).encode()
                self._send_json(502, err_payload)

        def do_GET(self) -> None:
            if self.path == "/" or self.path == "/index.html":
                html = UI_HTML_PATH.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)
                return
            if self.path.startswith("/v1/") or self.path in ("/health", "/healthz"):
                self._proxy("GET")
                return
            self.send_error(404, "Not Found")

        def do_POST(self) -> None:
            if self.path.startswith("/v1/"):
                self._proxy("POST")
                return
            self.send_error(404, "Not Found")

    return DemoHandler


def main() -> None:
    parser = argparse.ArgumentParser(description="QNX Decision Inference Demo Console Server")
    parser.add_argument("--port", type=int, default=3000, help="Local UI port (default: 3000)")
    parser.add_argument(
        "--upstream",
        default="http://127.0.0.1:18081",
        help="Upstream QNX ladecided HTTP URL (default: http://127.0.0.1:18081)",
    )
    args = parser.parse_args()

    if not UI_HTML_PATH.is_file():
        raise FileNotFoundError(f"Missing UI file: {UI_HTML_PATH}")

    server = ReusableTCPServer(("127.0.0.1", args.port), make_handler(args.upstream))
    print(f"[demo-ui] Serving Decision Console at http://127.0.0.1:{args.port}")
    print(f"[demo-ui] Proxying /v1/* & /health -> {args.upstream}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[demo-ui] Stopped.")


if __name__ == "__main__":
    main()
