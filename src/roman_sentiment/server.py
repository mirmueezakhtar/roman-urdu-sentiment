"""Tiny web server, standard library only.

GET  /              the demo page
POST /api/predict   {"text": "..."} or {"texts": ["...", "..."]}
"""

import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PAGE = os.path.join(os.path.dirname(__file__), "static", "index.html")
MAX_BODY = 100_000   # bytes, so nobody can post a 1GB request
MAX_TEXTS = 500


def make_handler(model):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code, body, ctype="application/json"):
            data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", f"{ctype}; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(data)

        def do_OPTIONS(self):
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "POST, GET, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.end_headers()

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                with open(PAGE, "rb") as f:
                    self._send(200, f.read(), "text/html")
            elif self.path == "/health":
                self._send(200, {"status": "ok", "labels": model.classes})
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):
            if self.path != "/api/predict":
                return self._send(404, {"error": "not found"})
            length = int(self.headers.get("Content-Length") or 0)
            if length > MAX_BODY:
                return self._send(413, {"error": "request too large"})
            try:
                body = json.loads(self.rfile.read(length) or b"{}")
            except json.JSONDecodeError:
                return self._send(400, {"error": "body must be JSON"})

            if isinstance(body.get("text"), str):
                return self._send(200, model.analyze(body["text"]))
            texts = body.get("texts")
            if isinstance(texts, list) and all(isinstance(t, str) for t in texts):
                if len(texts) > MAX_TEXTS:
                    return self._send(413, {"error": f"max {MAX_TEXTS} texts per request"})
                return self._send(200, {"results": [model.analyze(t) for t in texts]})
            self._send(400, {"error": 'send {"text": "..."} or {"texts": [...]}'})

        def log_message(self, fmt, *args):
            print(f"{self.address_string()} {fmt % args}")

    return Handler


def run(model, host="127.0.0.1", port=8000):
    server = ThreadingHTTPServer((host, port), make_handler(model))
    print(f"Open http://{host}:{port} in your browser (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()
