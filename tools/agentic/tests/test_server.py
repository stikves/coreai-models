# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from coreai_agentic import server


@pytest.fixture
def fake_server():
    """A local HTTP server: /ready answers 503 with a JSON body, /v1/stats 200, the rest 404."""

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            routes = {
                "/ready": (503, {"busy": False, "device_memory": {"refusing": "low memory"}}),
                "/v1/stats": (200, {"total_requests": 3}),
            }
            status, body = routes.get(self.path, (404, None))
            self.send_response(status)
            self.end_headers()
            if body is not None:
                self.wfile.write(json.dumps(body).encode())

        def log_message(self, *args):
            pass

    try:
        httpd = HTTPServer(("127.0.0.1", 0), Handler)
    except PermissionError:  # some sandboxes forbid listening sockets
        pytest.skip("cannot listen on 127.0.0.1 here")
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield httpd.server_address[1]
    httpd.shutdown()


def test_endpoints(fake_server):
    port = fake_server
    assert server.get_json(port, "/v1/stats") == {"total_requests": 3}
    assert server.get_json(port, "/ready")["device_memory"]["refusing"]  # 503 keeps its body
    assert server.get_json(port, "/health") is None  # 404 without JSON
    assert server.is_up(port)  # any answer means up
    assert server.wait_ready(port, timeout=1)


def test_nothing_listening():
    assert not server.is_up(1)
    assert server.get_json(1, "/ready") is None


def test_wait_ready_stops_when_the_server_exited(tmp_path):
    exited = tmp_path / "x.server-exited"
    exited.touch()
    start = time.monotonic()
    assert not server.wait_ready(1, timeout=30, exited=exited)
    assert time.monotonic() - start < 5
