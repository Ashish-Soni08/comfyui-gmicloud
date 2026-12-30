"""Shared test fixtures: in-process HTTP server and real binary PNG/WAV/MP4 helpers."""

from __future__ import annotations

import io
import json
import threading
import wave
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import numpy as np
import pytest
from PIL import Image

from comfyui_gmicloud.credentials import ApiKey, GMICredentials, OrgId


@dataclass
class RecordedRequest:
    method: str
    path: str
    headers: dict[str, str]
    body: bytes

    def json(self) -> Any:
        return json.loads(self.body.decode("utf-8"))


RouteHandler = Callable[[RecordedRequest], tuple[int, dict[str, str], bytes]]


@dataclass
class MockHttpServer:
    server: ThreadingHTTPServer
    thread: threading.Thread
    routes: dict[tuple[str, str], RouteHandler] = field(default_factory=dict)
    recorded: list[RecordedRequest] = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock)

    @property
    def base_url(self) -> str:
        host, port = self.server.server_address[:2]
        host_str = host.decode("utf-8") if isinstance(host, bytes) else str(host)
        return f"http://{host_str}:{port}"

    def add_json_route(
        self,
        method: str,
        path: str,
        handler: Callable[[RecordedRequest], tuple[int, Any] | tuple[int, dict[str, str], Any]],
    ) -> None:
        def _wrapped(req: RecordedRequest) -> tuple[int, dict[str, str], bytes]:
            res = handler(req)
            if len(res) == 2:
                status, payload = res
                extra_headers: dict[str, str] = {}
            else:
                status, extra_headers, payload = res
            headers = {"Content-Type": "application/json", **extra_headers}
            return status, headers, json.dumps(payload).encode("utf-8")

        self.routes[(method.upper(), path)] = _wrapped

    def add_raw_route(self, method: str, path: str, handler: RouteHandler) -> None:
        self.routes[(method.upper(), path)] = handler

    def make_credentials(
        self,
        *,
        api_key: str = "gmi-test-secret-key",
        org_id: str | None = "org-test-123",
    ) -> GMICredentials:
        return GMICredentials(
            api_key=ApiKey(api_key),
            org_id=OrgId(org_id) if org_id is not None else None,
            request_queue_base_url=f"{self.base_url}/api/v1/ie/requestqueue/apikey",
            llm_base_url=f"{self.base_url}/v1",
            router_base_url=f"{self.base_url}/api/v1/ie/recommendation",
            timeout_seconds=10.0,
            allow_insecure_http=True,
        )


def _start_server() -> MockHttpServer:
    holder: dict[str, MockHttpServer] = {}

    class Handler(BaseHTTPRequestHandler):
        def _handle(self, method: str) -> None:
            mock = holder["mock"]
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length) if length > 0 else b""
            headers = {k.lower(): v for k, v in self.headers.items()}
            req = RecordedRequest(method=method, path=self.path, headers=headers, body=body)
            with mock.lock:
                mock.recorded.append(req)
                route = mock.routes.get((method, self.path))

            if route is None:
                self.send_response(404)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(
                    json.dumps({"error": f"No route for {method} {self.path}"}).encode()
                )
                return

            status, resp_headers, resp_body = route(req)
            self.send_response(status)
            for k, v in resp_headers.items():
                self.send_header(k, v)
            self.send_header("Content-Length", str(len(resp_body)))
            self.end_headers()
            if resp_body:
                self.wfile.write(resp_body)

        def do_GET(self) -> None:
            self._handle("GET")

        def do_POST(self) -> None:
            self._handle("POST")

        def do_PUT(self) -> None:
            self._handle("PUT")

        def log_message(self, format: str, *args: Any) -> None:
            del format, args

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    httpd.daemon_threads = True
    thread = threading.Thread(
        target=httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
    )
    mock = MockHttpServer(server=httpd, thread=thread)
    holder["mock"] = mock
    thread.start()
    return mock


@pytest.fixture()
def mock_server() -> Iterator[MockHttpServer]:
    srv = _start_server()
    try:
        yield srv
    finally:
        srv.server.shutdown()
        srv.server.server_close()


@pytest.fixture()
def secondary_server() -> Iterator[MockHttpServer]:
    """Second HTTP server on a distinct port to test cross-origin auth stripping."""
    srv = _start_server()
    try:
        yield srv
    finally:
        srv.server.shutdown()
        srv.server.server_close()


def make_png_bytes(
    width: int = 8,
    height: int = 6,
    *,
    color: tuple[int, int, int] | tuple[int, int, int, int] = (64, 128, 255),
) -> bytes:
    mode = "RGBA" if len(color) == 4 else "RGB"
    img = Image.new(mode, (width, height), color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def make_wav_bytes(
    *,
    sample_rate: int = 48000,
    channels: int = 2,
    num_frames: int = 480,
    sample_width: int = 2,
) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(sample_width)
        wf.setframerate(sample_rate)
        t = np.linspace(0.0, 1.0, num_frames, endpoint=False, dtype=np.float32)
        sine = np.sin(2.0 * np.pi * 440.0 * t)
        stereo = np.stack([sine * (0.5 if c == 0 else -0.5) for c in range(channels)], axis=-1)
        if sample_width == 2:
            pcm = (stereo * 32767.0).astype("<i2").tobytes()
        elif sample_width == 1:
            pcm = ((stereo * 127.0) + 128.0).astype(np.uint8).tobytes()
        elif sample_width == 3:
            scaled = (stereo * 8388607.0).astype("<i4").reshape(-1)
            raw = bytearray()
            for val in scaled:
                raw.extend(int(val).to_bytes(4, "little", signed=True)[:3])
            pcm = bytes(raw)
        else:
            pcm = (stereo * 2147483647.0).astype("<i4").tobytes()
        wf.writeframes(pcm)
    return buf.getvalue()


SAMPLE_MP4_BYTES = (
    b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom"
    b"\x00\x00\x00\x08free"
    b"\x00\x00\x00\x10mdatFAKEVIDEO1"
)
