from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

SUBSCRIPTION_PATH = "/nnwdaf-mlmodelmonitor/v1/subscriptions"


class GoStandIn(ThreadingHTTPServer):
    """A local server answering Go's internal Model Monitor API for one subscription."""

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _GoHandler)
        self.url = f"http://127.0.0.1:{self.server_port}"


class _GoHandler(BaseHTTPRequestHandler):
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
