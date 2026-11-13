import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from nwdaf_context import GoContext

from py_mtlf.wire.internal_api import NWDAF_CONTEXT_PATH

SUBSCRIPTION_PATH = "/nnwdaf-mlmodelmonitor/v1/subscriptions"


class GoStandIn(ThreadingHTTPServer):
    """A local server answering Go's NWDAF context and, for one subscription,
    its internal Model Monitor API."""

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _GoHandler)
        self.url = f"http://127.0.0.1:{self.server_port}"


class _GoHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        found = self.path == NWDAF_CONTEXT_PATH
        body = json.dumps(GoContext().payload()).encode() if found else b""
        self.send_response(200 if found else 404)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        body = self.rfile.read(int(self.headers["Content-Length"]))
        self.send_response(201)
        self.send_header("Location", f"http://127.0.0.1:8080{SUBSCRIPTION_PATH}/sub-1")
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_DELETE(self) -> None:
        self.send_response(204)
        self.end_headers()

    def log_message(self, *_args) -> None:
        pass
