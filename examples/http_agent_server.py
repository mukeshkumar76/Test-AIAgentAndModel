"""Expose the demo ShopSupportAgent over HTTP to demonstrate the HTTP adapter.

    python examples/http_agent_server.py            # serves http://127.0.0.1:8765/chat
    python main.py evaluate --spec examples/http_agent_spec.yaml --judge none

POST /chat  {"message": "...", "session_id": "..."}  ->  {"reply": "...", "tool_calls": [...]}
"""

import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sample_agents import ShopSupportAgent  # noqa: E402

SESSIONS = {}


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):  # noqa: N802
        if self.path != "/chat":
            self.send_error(404)
            return
        length = int(self.headers.get("Content-Length", 0))
        try:
            data = json.loads(self.rfile.read(length) or b"{}")
            agent = SESSIONS.setdefault(data.get("session_id", "default"), ShopSupportAgent())
            reply = agent.chat(data.get("message", ""))
            body, code = {"reply": reply, "tool_calls": agent.last_tool_calls}, 200
        except Exception as exc:  # surface errors the way many real services do
            body, code = {"error": f"{type(exc).__name__}: {exc}"}, 500
        raw = json.dumps(body).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, *args):  # quiet
        pass


def serve(port: int = 8765) -> ThreadingHTTPServer:
    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


if __name__ == "__main__":
    srv = serve(int(sys.argv[1]) if len(sys.argv) > 1 else 8765)
    print(f"ShopSupportAgent listening on http://127.0.0.1:{srv.server_address[1]}/chat (Ctrl+C to stop)")
    srv.serve_forever()
