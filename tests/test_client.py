"""Real HTTP round-trip tests for RequestQueueClient and LlmClient."""

from __future__ import annotations

import traceback
from collections.abc import Iterator

import httpx
import pytest

from comfyui_gmicloud import client as client_mod
from comfyui_gmicloud.client import LlmClient, RequestQueueClient
from comfyui_gmicloud.credentials import ModelId, PublicMediaUrl, RequestId
from comfyui_gmicloud.errors import (
    GMIApiError,
    GMIAuthError,
    GMIJobFailedError,
    GMIJobTimeoutError,
    GMINetworkError,
    GMIProtocolError,
    GMIRateLimitError,
    GMIValidationError,
)
from tests.conftest import MockHttpServer, RecordedRequest


def test_sync_immediate_completion_inworld_style(mock_server: MockHttpServer) -> None:
    def submit(req: RecordedRequest) -> tuple[int, dict[str, object]]:
        assert req.headers["authorization"] == "Bearer gmi-test-secret-key"
        assert req.headers["x-organization-id"] == "org-test-123"
        assert req.json()["model"] == "inworld-tts-2"
        return 200, {
            "request_id": "req-sync-1",
            "model": "inworld-tts-2",
            "status": "success",
            "outcome": {"audio_url": f"{mock_server.base_url}/files/a.wav"},
        }

    mock_server.add_json_route("POST", "/api/v1/ie/requestqueue/apikey/requests", submit)

    with RequestQueueClient(mock_server.make_credentials(), sleep_fn=lambda _: None) as client:
        job = client.submit_and_wait(ModelId("inworld-tts-2"), {"text": "Hi"})

    assert job.request_id == "req-sync-1"
    assert job.outcome == {"audio_url": f"{mock_server.base_url}/files/a.wav"}
    assert len(mock_server.recorded) == 1


def test_sync_success_without_inline_outcome_triggers_single_get(
    mock_server: MockHttpServer,
) -> None:
    mock_server.add_json_route(
        "POST",
        "/api/v1/ie/requestqueue/apikey/requests",
        lambda _req: (
            200,
            {
                "request_id": "req-minimax-1",
                "model": "minimax-tts-speech-2.8-hd",
                "status": "success",
            },
        ),
    )
    mock_server.add_json_route(
        "GET",
        "/api/v1/ie/requestqueue/apikey/requests/req-minimax-1",
        lambda _req: (
            200,
            {
                "request_id": "req-minimax-1",
                "model": "minimax-tts-speech-2.8-hd",
                "status": "success",
                "outcome": {"media_urls": [{"id": "1", "url": f"{mock_server.base_url}/a.mp3"}]},
            },
        ),
    )

    with RequestQueueClient(mock_server.make_credentials(), sleep_fn=lambda _: None) as client:
        job = client.submit_and_wait(ModelId("minimax-tts-speech-2.8-hd"), {"text": "Hi"})

    assert job.outcome == {"media_urls": [{"id": "1", "url": f"{mock_server.base_url}/a.mp3"}]}
    assert [r.method for r in mock_server.recorded] == ["POST", "GET"]


def test_sync_success_with_eventually_consistent_outcome_retries_until_hydrated(
    mock_server: MockHttpServer,
) -> None:
    polls = iter(
        [
            {"request_id": "req-ec-1", "model": "minimax-tts-speech-2.8-hd", "status": "success"},
            {
                "request_id": "req-ec-1",
                "model": "minimax-tts-speech-2.8-hd",
                "status": "processing",
            },
            {
                "request_id": "req-ec-1",
                "model": "minimax-tts-speech-2.8-hd",
                "status": "success",
                "outcome": {"audio_url": f"{mock_server.base_url}/out.mp3"},
            },
        ]
    )
    mock_server.add_json_route(
        "POST",
        "/api/v1/ie/requestqueue/apikey/requests",
        lambda _r: (
            200,
            {"request_id": "req-ec-1", "model": "minimax-tts-speech-2.8-hd", "status": "success"},
        ),
    )
    mock_server.add_json_route(
        "GET",
        "/api/v1/ie/requestqueue/apikey/requests/req-ec-1",
        lambda _r: (200, next(polls)),
    )

    sleeps: list[float] = []
    with RequestQueueClient(mock_server.make_credentials(), sleep_fn=sleeps.append) as client:
        job = client.submit_and_wait(
            ModelId("minimax-tts-speech-2.8-hd"),
            {"text": "Hi"},
            poll_interval_seconds=1.0,
            max_wait_seconds=30.0,
        )

    assert job.outcome == {"audio_url": f"{mock_server.base_url}/out.mp3"}
    assert len(sleeps) == 2


def test_async_polling_queued_to_processing_to_success(mock_server: MockHttpServer) -> None:
    polls = iter(
        [
            {"request_id": "req-async", "model": "veo-3.1-fast-generate-001", "status": "queued"},
            {
                "request_id": "req-async",
                "model": "veo-3.1-fast-generate-001",
                "status": "processing",
            },
            {
                "request_id": "req-async",
                "model": "veo-3.1-fast-generate-001",
                "status": "success",
                "outcome": {"video_url": f"{mock_server.base_url}/v.mp4"},
            },
        ]
    )
    mock_server.add_json_route(
        "POST",
        "/api/v1/ie/requestqueue/apikey/requests",
        lambda _req: (
            200,
            {
                "request_id": "req-async",
                "model": "veo-3.1-fast-generate-001",
                "status": "dispatched",
            },
        ),
    )
    mock_server.add_json_route(
        "GET",
        "/api/v1/ie/requestqueue/apikey/requests/req-async",
        lambda _req: (200, next(polls)),
    )

    sleeps: list[float] = []
    with RequestQueueClient(mock_server.make_credentials(), sleep_fn=sleeps.append) as client:
        job = client.submit_and_wait(
            ModelId("veo-3.1-fast-generate-001"),
            {"prompt": "Waves"},
            poll_interval_seconds=2.0,
            max_wait_seconds=60.0,
        )

    assert job.outcome == {"video_url": f"{mock_server.base_url}/v.mp4"}
    assert len(sleeps) == 3
    assert sleeps[0] == 2.0
    assert sleeps[1] > sleeps[0]


def test_transient_429_during_poll_backs_off_and_recovers_and_preserves_request_id(
    mock_server: MockHttpServer,
) -> None:
    poll_responses = iter(
        [
            (429, {"Retry-After": "4.0"}, {"error": "rate limited"}),
            (
                200,
                {},
                {
                    "request_id": "req-rl-ok",
                    "model": "wan3.0-video",
                    "status": "success",
                    "outcome": {"video_url": f"{mock_server.base_url}/ok.mp4"},
                },
            ),
        ]
    )
    mock_server.add_json_route(
        "POST",
        "/api/v1/ie/requestqueue/apikey/requests",
        lambda _r: (
            200,
            {"request_id": "req-rl-ok", "model": "wan3.0-video", "status": "queued"},
        ),
    )
    mock_server.add_json_route(
        "GET",
        "/api/v1/ie/requestqueue/apikey/requests/req-rl-ok",
        lambda _r: next(poll_responses),
    )

    sleeps: list[float] = []
    now = [0.0]

    def fake_sleep(dt: float) -> None:
        sleeps.append(dt)
        now[0] += dt

    with RequestQueueClient(
        mock_server.make_credentials(),
        sleep_fn=fake_sleep,
        monotonic_fn=lambda: now[0],
    ) as client:
        job = client.submit_and_wait(
            ModelId("wan3.0-video"),
            {"prompt": "Waves"},
            poll_interval_seconds=1.0,
            max_wait_seconds=30.0,
        )
    assert job.request_id == "req-rl-ok"
    assert 4.0 in sleeps

    # When 429 exhausts max_wait_seconds, raised GMIRateLimitError carries request_id
    mock_server.add_json_route(
        "POST",
        "/api/v1/ie/requestqueue/apikey/requests",
        lambda _r: (
            200,
            {"request_id": "req-rl-fail", "model": "wan3.0-video", "status": "queued"},
        ),
    )
    mock_server.add_json_route(
        "GET",
        "/api/v1/ie/requestqueue/apikey/requests/req-rl-fail",
        lambda _r: (429, {"Retry-After": "10"}, {"error": "still limited"}),
    )
    now2 = [0.0]

    def fake_sleep2(dt: float) -> None:
        now2[0] += dt

    with (
        RequestQueueClient(
            mock_server.make_credentials(),
            sleep_fn=fake_sleep2,
            monotonic_fn=lambda: now2[0],
        ) as client,
        pytest.raises(GMIRateLimitError) as rl_exc,
    ):
        client.submit_and_wait(
            ModelId("wan3.0-video"),
            {"prompt": "Waves"},
            poll_interval_seconds=2.0,
            max_wait_seconds=3.0,
        )
    assert rl_exc.value.request_id == "req-rl-fail"
    assert "req-rl-fail" in str(rl_exc.value)


def test_get_request_rejects_path_traversal_and_encodes_valid_id(
    mock_server: MockHttpServer,
) -> None:
    with RequestQueueClient(mock_server.make_credentials()) as client:
        for bad_id in ("../../admin?x=1", "../secret", "a/b", "..", "."):
            with pytest.raises(GMIValidationError):
                client.get_request(RequestId(bad_id))
        assert mock_server.recorded == []

        mock_server.add_json_route(
            "GET",
            "/api/v1/ie/requestqueue/apikey/requests/req%3A42",
            lambda _r: (
                200,
                {"request_id": "req:42", "model": "wan3.0-video", "status": "queued"},
            ),
        )
        state = client.get_request(RequestId("req:42"))
        assert state.request_id == RequestId("req:42")


def test_two_step_upload_api_strips_auth_on_presigned_put(
    mock_server: MockHttpServer,
    secondary_server: MockHttpServer,
) -> None:
    uploaded_payloads: list[bytes] = []

    mock_server.add_json_route(
        "POST",
        "/api/v1/ie/requestqueue/apikey/upload-url",
        lambda req: (
            (
                200,
                {
                    "upload_url": f"{secondary_server.base_url}/gcs-upload/file1.png?sig=xyz",
                    "public_url": f"{secondary_server.base_url}/gcs-public/file1.png",
                },
            )
            if req.json() == {"file_type": "png"}
            else (400, {"error": "bad file_type"})
        ),
    )

    def handle_put(req: RecordedRequest) -> tuple[int, dict[str, str], bytes]:
        assert "authorization" not in req.headers
        assert "x-organization-id" not in req.headers
        assert req.headers["content-type"] == "image/png"
        uploaded_payloads.append(req.body)
        return 200, {}, b""

    secondary_server.add_raw_route("PUT", "/gcs-upload/file1.png?sig=xyz", handle_put)

    with RequestQueueClient(mock_server.make_credentials()) as client:
        public_url = client.upload_bytes(b"\x89PNGfakepayload", "png")

    assert public_url == PublicMediaUrl(f"{secondary_server.base_url}/gcs-public/file1.png")
    assert uploaded_payloads == [b"\x89PNGfakepayload"]


def test_cross_origin_redirect_strips_authorization_header(
    mock_server: MockHttpServer,
    secondary_server: MockHttpServer,
) -> None:
    mock_server.add_raw_route(
        "GET",
        "/api/v1/ie/requestqueue/apikey/models",
        lambda _req: (
            302,
            {"Location": f"{secondary_server.base_url}/redirected-models"},
            b"",
        ),
    )

    def secondary_models(req: RecordedRequest) -> tuple[int, dict[str, object]]:
        assert "authorization" not in req.headers
        assert "x-organization-id" not in req.headers
        return 200, {"model_ids": ["seedream-5.0-lite"]}

    secondary_server.add_json_route("GET", "/redirected-models", secondary_models)

    with RequestQueueClient(mock_server.make_credentials()) as client:
        models = client.list_models()

    assert models == (ModelId("seedream-5.0-lite"),)


@pytest.mark.parametrize("redirect_code", [301, 302, 303])
def test_post_redirect_301_302_303_rewrites_to_get_and_strips_body_headers(
    mock_server: MockHttpServer,
    redirect_code: int,
) -> None:
    mock_server.add_raw_route(
        "POST",
        "/api/v1/ie/requestqueue/apikey/requests",
        lambda _req: (
            redirect_code,
            {"Location": f"{mock_server.base_url}/after-redirect"},
            b"",
        ),
    )

    def handle_get(req: RecordedRequest) -> tuple[int, dict[str, object]]:
        assert req.method == "GET"
        assert req.body == b""
        assert "content-type" not in req.headers
        assert "content-length" not in req.headers
        return 200, {"request_id": "req-redir", "model": "wan3.0-video", "status": "queued"}

    mock_server.add_json_route("GET", "/after-redirect", handle_get)

    with RequestQueueClient(mock_server.make_credentials()) as client:
        state = client.submit_request(ModelId("wan3.0-video"), {"prompt": "Test"})
    assert state.request_id == RequestId("req-redir")


def test_download_bytes_never_sends_authorization_and_streams_under_cap(
    secondary_server: MockHttpServer,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def serve_artifact(req: RecordedRequest) -> tuple[int, dict[str, str], bytes]:
        assert "authorization" not in req.headers
        assert "x-organization-id" not in req.headers
        return 200, {"Content-Type": "application/octet-stream"}, b"artifact-bytes"

    secondary_server.add_raw_route("GET", "/artifacts/out.bin", serve_artifact)
    creds = secondary_server.make_credentials()
    with RequestQueueClient(creds) as client:
        data = client.download_bytes(f"{secondary_server.base_url}/artifacts/out.bin")
    assert data == b"artifact-bytes"

    # Streaming cap enforcement: Content-Length rejected before reading body, and
    # chunked streams without Content-Length abort mid-stream before full buffering.
    monkeypatch.setattr(client_mod, "_MAX_DOWNLOAD_BYTES", 1024)
    chunks_yielded = [0]

    class OversizedStream(httpx.SyncByteStream):
        def __iter__(self) -> Iterator[bytes]:
            # Each raw chunk >= _DOWNLOAD_CHUNK_SIZE (64 KiB) so httpx delivers one
            # chunk per iteration regardless of its internal chunk regrouping.
            for _ in range(100):
                chunks_yielded[0] += 1
                yield b"x" * 65536

    def mock_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/huge-cl":
            return httpx.Response(
                200, headers={"Content-Length": "999999"}, stream=OversizedStream()
            )
        return httpx.Response(200, stream=OversizedStream())

    with (
        httpx.Client(transport=httpx.MockTransport(mock_handler), follow_redirects=False) as http,
        RequestQueueClient(creds, http_client=http) as rq,
    ):
        with pytest.raises(GMIProtocolError, match="Content-Length"):
            rq.download_bytes(f"{secondary_server.base_url}/huge-cl")
        assert chunks_yielded[0] == 0

        with pytest.raises(GMIProtocolError, match="safety limit"):
            rq.download_bytes(f"{secondary_server.base_url}/huge-chunked")
        # Aborted during the very first 64 KiB chunk (64 KiB > 1024 cap), never
        # consuming the remaining 99 chunks (~6.4 MiB total).
        assert chunks_yielded[0] == 1


def test_network_error_raises_gmi_network_error_with_none_status_code(
    mock_server: MockHttpServer,
) -> None:
    def raise_connect_error(req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=req)

    with (
        httpx.Client(transport=httpx.MockTransport(raise_connect_error)) as http,
        RequestQueueClient(
            mock_server.make_credentials(),
            http_client=http,
            sleep_fn=lambda _: None,
            max_idempotent_retries=0,
        ) as rq,
        pytest.raises(GMINetworkError) as exc_info,
    ):
        rq.list_models()
    assert isinstance(exc_info.value, GMIApiError)
    assert exc_info.value.status_code is None
    assert "connection refused" in str(exc_info.value)


def test_job_failed_error_redacts_api_key_in_message_detail_and_traceback(
    mock_server: MockHttpServer,
) -> None:
    secret = "gmi-super-secret-live-token-9876"
    creds = mock_server.make_credentials(api_key=secret)

    # Immediate failure on POST
    mock_server.add_json_route(
        "POST",
        "/api/v1/ie/requestqueue/apikey/requests",
        lambda _req: (
            200,
            {
                "request_id": "req-fail-post",
                "model": "gemini-2.5-flash-image",
                "status": "failed",
                "error_message": f"upstream auth failed for {secret}",
            },
        ),
    )
    with RequestQueueClient(creds, sleep_fn=lambda _: None) as client:
        try:
            client.submit_and_wait(ModelId("gemini-2.5-flash-image"), {"prompt": "Cabin"})
            pytest.fail("Expected GMIJobFailedError on immediate failure")
        except GMIJobFailedError as exc:
            tb = traceback.format_exc()
            assert exc.status == "failed"
            assert secret not in str(exc)
            assert secret not in repr(exc)
            assert secret not in exc.detail
            assert secret not in tb
            assert "***" in str(exc)
            assert "***" in exc.detail

    # Failure observed on subsequent GET poll
    mock_server.add_json_route(
        "POST",
        "/api/v1/ie/requestqueue/apikey/requests",
        lambda _req: (
            200,
            {
                "request_id": "req-fail-poll",
                "model": "gemini-2.5-flash-image",
                "status": "queued",
            },
        ),
    )
    mock_server.add_json_route(
        "GET",
        "/api/v1/ie/requestqueue/apikey/requests/req-fail-poll",
        lambda _req: (
            200,
            {
                "request_id": "req-fail-poll",
                "model": "gemini-2.5-flash-image",
                "status": "failed",
                "error": f"worker rejected bearer {secret}",
            },
        ),
    )
    with RequestQueueClient(creds, sleep_fn=lambda _: None) as client:
        try:
            client.submit_and_wait(ModelId("gemini-2.5-flash-image"), {"prompt": "Cabin"})
            pytest.fail("Expected GMIJobFailedError on polled failure")
        except GMIJobFailedError as exc:
            tb = traceback.format_exc()
            assert secret not in str(exc)
            assert secret not in repr(exc)
            assert secret not in exc.detail
            assert secret not in tb
            assert "***" in str(exc)
            assert "***" in exc.detail


def test_network_error_suppresses_raw_httpx_cause_and_redacts_secret_in_traceback(
    mock_server: MockHttpServer,
) -> None:
    secret = "gmi-super-secret-network-token-4321"
    creds = mock_server.make_credentials(api_key=secret)

    # 1. Authenticated API call failing with httpx.ConnectError carrying Authorization header
    def raise_auth_connect_error(req: httpx.Request) -> httpx.Response:
        assert req.headers.get("authorization") == f"Bearer {secret}"
        raise httpx.ConnectError(f"dial tcp failed with key={secret}", request=req)

    with (
        httpx.Client(transport=httpx.MockTransport(raise_auth_connect_error)) as http,
        RequestQueueClient(
            creds,
            http_client=http,
            sleep_fn=lambda _: None,
            max_idempotent_retries=0,
        ) as rq,
    ):
        try:
            rq.list_models()
            pytest.fail("Expected GMINetworkError on authenticated request")
        except GMINetworkError as exc:
            tb = traceback.format_exc()
            assert exc.__cause__ is None
            assert exc.__context__ is None
            assert secret not in str(exc)
            assert secret not in repr(exc)
            assert secret not in exc.body_excerpt
            assert secret not in tb
            assert "ConnectError" in str(exc)
            assert "***" in str(exc)
            assert "***" in exc.body_excerpt

    # 2. Artifact download failing with httpx.ReadTimeout
    def raise_download_timeout(req: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout(f"timed out reading {secret}", request=req)

    with (
        httpx.Client(transport=httpx.MockTransport(raise_download_timeout)) as http,
        RequestQueueClient(
            creds,
            http_client=http,
            sleep_fn=lambda _: None,
            max_idempotent_retries=0,
        ) as rq,
    ):
        try:
            rq.download_bytes(f"{mock_server.base_url}/artifacts/out.bin")
            pytest.fail("Expected GMINetworkError on download")
        except GMINetworkError as exc:
            tb = traceback.format_exc()
            assert exc.__cause__ is None
            assert exc.__context__ is None
            assert secret not in str(exc)
            assert secret not in repr(exc)
            assert secret not in exc.body_excerpt
            assert secret not in tb
            assert "ReadTimeout" in str(exc)
            assert "***" in str(exc)
            assert "***" in exc.body_excerpt


def test_retry_safety_post_never_retried_get_retried(mock_server: MockHttpServer) -> None:
    post_calls = 0

    def failing_post(_req: RecordedRequest) -> tuple[int, dict[str, object]]:
        nonlocal post_calls
        post_calls += 1
        return 503, {"error": "temporary overload"}

    mock_server.add_json_route("POST", "/api/v1/ie/requestqueue/apikey/requests", failing_post)

    with (
        RequestQueueClient(mock_server.make_credentials(), sleep_fn=lambda _: None) as client,
        pytest.raises(GMIApiError) as exc_info,
    ):
        client.submit_request(ModelId("seedream-5.0-lite"), {"prompt": "Test"})
    assert exc_info.value.status_code == 503
    assert post_calls == 1

    get_calls = 0

    def flaky_get(_req: RecordedRequest) -> tuple[int, dict[str, object]]:
        nonlocal get_calls
        get_calls += 1
        if get_calls == 1:
            return 503, {"error": "transient"}
        return 200, {"model_ids": ["wan3.0-video"]}

    mock_server.add_json_route("GET", "/api/v1/ie/requestqueue/apikey/models", flaky_get)
    with RequestQueueClient(mock_server.make_credentials(), sleep_fn=lambda _: None) as client:
        assert client.list_models() == (ModelId("wan3.0-video"),)
    assert get_calls == 2


def test_error_mapping_401_429_failed_cancelled_timeout_interrupt_and_nan_timing(
    mock_server: MockHttpServer,
) -> None:
    # Non-finite timing rejected before any HTTP call
    with RequestQueueClient(mock_server.make_credentials()) as client:
        with pytest.raises(GMIValidationError, match="poll_interval_seconds"):
            client.submit_and_wait(
                ModelId("wan3.0-video"), {"prompt": "x"}, poll_interval_seconds=float("nan")
            )
        with pytest.raises(GMIValidationError, match="max_wait_seconds"):
            client.submit_and_wait(
                ModelId("wan3.0-video"), {"prompt": "x"}, max_wait_seconds=float("inf")
            )

    # 401 -> GMIAuthError
    mock_server.add_json_route(
        "GET",
        "/api/v1/ie/requestqueue/apikey/models",
        lambda _req: (401, {"error": "invalid token"}),
    )
    with (
        RequestQueueClient(mock_server.make_credentials()) as client,
        pytest.raises(GMIAuthError),
    ):
        client.list_models()

    # 429 with Retry-After -> GMIRateLimitError
    mock_server.add_json_route(
        "GET",
        "/api/v1/ie/requestqueue/apikey/models",
        lambda _req: (429, {"Retry-After": "12.5"}, {"error": "slow down"}),
    )
    with (
        RequestQueueClient(mock_server.make_credentials()) as client,
        pytest.raises(GMIRateLimitError) as rl_exc,
    ):
        client.list_models()
    assert rl_exc.value.retry_after_seconds == 12.5

    # Failed job -> GMIJobFailedError
    mock_server.add_json_route(
        "POST",
        "/api/v1/ie/requestqueue/apikey/requests",
        lambda _req: (
            200,
            {"request_id": "req-fail", "model": "wan3.0-video", "status": "failed", "error": "bad"},
        ),
    )
    with (
        RequestQueueClient(mock_server.make_credentials()) as client,
        pytest.raises(GMIJobFailedError) as fail_exc,
    ):
        client.submit_and_wait(ModelId("wan3.0-video"), {"prompt": "x"})
    assert fail_exc.value.status == "failed"

    # Timeout -> GMIJobTimeoutError
    now = [0.0]

    def fake_sleep(dt: float) -> None:
        now[0] += dt

    mock_server.add_json_route(
        "POST",
        "/api/v1/ie/requestqueue/apikey/requests",
        lambda _req: (200, {"request_id": "req-slow", "model": "wan3.0-video", "status": "queued"}),
    )
    mock_server.add_json_route(
        "GET",
        "/api/v1/ie/requestqueue/apikey/requests/req-slow",
        lambda _req: (
            200,
            {"request_id": "req-slow", "model": "wan3.0-video", "status": "processing"},
        ),
    )
    with (
        RequestQueueClient(
            mock_server.make_credentials(),
            sleep_fn=fake_sleep,
            monotonic_fn=lambda: now[0],
        ) as client,
        pytest.raises(GMIJobTimeoutError) as to_exc,
    ):
        client.submit_and_wait(
            ModelId("wan3.0-video"),
            {"prompt": "x"},
            poll_interval_seconds=2.0,
            max_wait_seconds=5.0,
        )
    assert to_exc.value.request_id == "req-slow"

    # Interrupt callback aborts mid-poll immediately
    class FakeInterrupt(RuntimeError):
        pass

    def raise_interrupt() -> None:
        raise FakeInterrupt("User pressed Cancel")

    with (
        RequestQueueClient(mock_server.make_credentials(), sleep_fn=lambda _: None) as client,
        pytest.raises(FakeInterrupt),
    ):
        client.submit_and_wait(
            ModelId("wan3.0-video"),
            {"prompt": "x"},
            check_interrupted=raise_interrupt,
        )


def test_llm_client_chat_and_autoroute(mock_server: MockHttpServer) -> None:
    mock_server.add_json_route(
        "GET",
        "/v1/models",
        lambda _req: (200, {"object": "list", "data": [{"id": "deepseek-ai/DeepSeek-V3-0324"}]}),
    )
    mock_server.add_json_route(
        "POST",
        "/v1/chat/completions",
        lambda req: (
            200,
            {
                "id": "cmpl-1",
                "model": req.json()["model"],
                "choices": [{"message": {"role": "assistant", "content": "Expanded prompt"}}],
            },
        ),
    )
    mock_server.add_json_route(
        "POST",
        "/api/v1/ie/recommendation/autoroute",
        lambda req: (
            (
                200,
                {
                    "model": "Qwen/Qwen3-235B",
                    "message": {"role": "assistant", "content": f"Routed ({req.json()['mode']})"},
                    "routing_metadata": {
                        "selected_model": "deepseek-ai/DeepSeek-V3-0324",
                        "selected_mode": req.json()["mode"],
                    },
                },
            )
            if req.json()["stream"] is False
            else (400, {"error": "stream must be false"})
        ),
    )

    with LlmClient(mock_server.make_credentials()) as llm:
        assert llm.list_models() == (ModelId("deepseek-ai/DeepSeek-V3-0324"),)
        direct = llm.chat_completion(
            ModelId("deepseek-ai/DeepSeek-V3-0324"),
            [{"role": "user", "content": "Cabin"}],
        )
        assert direct.content == "Expanded prompt"

        routed = llm.autoroute([{"role": "user", "content": "Cabin"}], mode="balanced")
        assert routed.content == "Routed (balanced)"
        assert routed.model == ModelId("deepseek-ai/DeepSeek-V3-0324")
