"""End-to-end orchestration tests for services.py against a real local HTTP server."""

from __future__ import annotations

import threading

import numpy as np
import pytest

from comfyui_gmicloud.client import LlmClient, RequestQueueClient
from comfyui_gmicloud.credentials import ModelId
from comfyui_gmicloud.errors import GMIValidationError
from comfyui_gmicloud.models import (
    DirectLlmTarget,
    ImageGenerationParams,
    ImageToVideoParams,
    PromptEnhancerParams,
    RouterTarget,
    TextToSpeechParams,
    TextToVideoParams,
)
from comfyui_gmicloud.services import (
    enhance_prompt,
    generate_image,
    generate_image_to_video,
    generate_speech,
    generate_text_to_video,
)
from tests.conftest import (
    SAMPLE_MP4_BYTES,
    MockHttpServer,
    RecordedRequest,
    make_png_bytes,
    make_wav_bytes,
)


def test_generate_image_with_multi_reference_uploads_and_multi_downloads_preserves_order(
    mock_server: MockHttpServer,
    secondary_server: MockHttpServer,
) -> None:
    png_out_1 = make_png_bytes(10, 8, color=(20, 200, 120))
    png_out_2 = make_png_bytes(10, 8, color=(200, 40, 20))
    ref_1 = make_png_bytes(6, 6, color=(255, 10, 10))
    ref_2 = make_png_bytes(6, 6, color=(10, 255, 10))
    captured_payload: dict[str, object] = {}
    lock = threading.Lock()
    counter = [0]
    uploaded_by_url: dict[str, bytes] = {}

    def presign(_req: RecordedRequest) -> tuple[int, dict[str, object]]:
        with lock:
            counter[0] += 1
            idx = counter[0]
        return 200, {
            "upload_url": f"{secondary_server.base_url}/up/ref_{idx}.png",
            "public_url": f"{secondary_server.base_url}/pub/ref_{idx}.png",
        }

    mock_server.add_json_route("POST", "/api/v1/ie/requestqueue/apikey/upload-url", presign)
    for idx in (1, 2):

        def _make_put(slot: int):
            def _put(req: RecordedRequest) -> tuple[int, dict[str, str], bytes]:
                with lock:
                    uploaded_by_url[f"{secondary_server.base_url}/pub/ref_{slot}.png"] = req.body
                return 200, {}, b""

            return _put

        secondary_server.add_raw_route("PUT", f"/up/ref_{idx}.png", _make_put(idx))

    secondary_server.add_raw_route(
        "GET", "/out/gen1.png", lambda _r: (200, {"Content-Type": "image/png"}, png_out_1)
    )
    secondary_server.add_raw_route(
        "GET", "/out/gen2.png", lambda _r: (200, {"Content-Type": "image/png"}, png_out_2)
    )

    def submit(req: RecordedRequest) -> tuple[int, dict[str, object]]:
        captured_payload.update(req.json()["payload"])
        return 200, {
            "request_id": "req-img-1",
            "model": "seedream-5.0-lite",
            "status": "success",
            "outcome": {
                "media_urls": [
                    {"id": "0", "url": f"{secondary_server.base_url}/out/gen1.png"},
                    {"id": "1", "url": f"{secondary_server.base_url}/out/gen2.png"},
                ]
            },
        }

    mock_server.add_json_route("POST", "/api/v1/ie/requestqueue/apikey/requests", submit)

    creds = mock_server.make_credentials()
    with RequestQueueClient(creds, sleep_fn=lambda _: None) as rq:
        res = generate_image(
            creds,
            ImageGenerationParams(prompt="Forest house", model="seedream-5.0-lite", num_images=2),
            reference_image_bytes=(ref_1, ref_2),
            client=rq,
        )

    sent_refs = captured_payload["image"]
    assert isinstance(sent_refs, list) and len(sent_refs) == 2
    assert [uploaded_by_url[u] for u in sent_refs] == [ref_1, ref_2]
    assert captured_payload["sequential_image_generation"] == "auto"
    assert res.images_np.shape == (2, 8, 10, 3)
    assert res.images_np.dtype == np.float32
    # Order of decoded frames matches outcome URLs (green first, red second)
    assert float(res.images_np[0, 0, 0, 1]) > float(res.images_np[0, 0, 0, 0])
    assert float(res.images_np[1, 0, 0, 0]) > float(res.images_np[1, 0, 0, 1])
    assert res.request_id == "req-img-1"


def test_preflight_validation_rejects_bad_timing_or_model_before_any_upload(
    mock_server: MockHttpServer,
) -> None:
    creds = mock_server.make_credentials()
    frame = make_png_bytes(4, 4)

    with RequestQueueClient(creds, sleep_fn=lambda _: None) as rq:
        with pytest.raises(GMIValidationError, match="max_wait_seconds"):
            generate_image(
                creds,
                ImageGenerationParams(prompt="Test", max_wait_seconds=0),
                reference_image_bytes=(frame,),
                client=rq,
            )
        with pytest.raises(GMIValidationError, match="poll_interval_seconds"):
            generate_image_to_video(
                creds,
                ImageToVideoParams(prompt="Pan", poll_interval_seconds=float("nan")),
                first_frame_bytes=frame,
                client=rq,
            )
        with pytest.raises(GMIValidationError, match="last_frame"):
            generate_image_to_video(
                creds,
                ImageToVideoParams(model="kling-3.0-turbo-i2v", duration_seconds=3),
                first_frame_bytes=frame,
                last_frame_bytes=frame,
                client=rq,
            )

    assert mock_server.recorded == []


def test_generate_text_to_video_and_image_to_video(
    mock_server: MockHttpServer,
    secondary_server: MockHttpServer,
) -> None:
    lock = threading.Lock()
    upload_counter = [0]
    uploaded_by_url: dict[str, bytes] = {}
    first_png = make_png_bytes(4, 4, color=(200, 100, 50))
    last_png = make_png_bytes(4, 4, color=(10, 20, 30))

    def presign(_req: RecordedRequest) -> tuple[int, dict[str, object]]:
        with lock:
            upload_counter[0] += 1
            idx = upload_counter[0]
        return 200, {
            "upload_url": f"{secondary_server.base_url}/up/frame_{idx}.png",
            "public_url": f"{secondary_server.base_url}/pub/frame_{idx}.png",
        }

    mock_server.add_json_route("POST", "/api/v1/ie/requestqueue/apikey/upload-url", presign)
    for idx in (1, 2):

        def _make_put(slot: int):
            def _put(req: RecordedRequest) -> tuple[int, dict[str, str], bytes]:
                with lock:
                    uploaded_by_url[f"{secondary_server.base_url}/pub/frame_{slot}.png"] = req.body
                return 200, {}, b""

            return _put

        secondary_server.add_raw_route("PUT", f"/up/frame_{idx}.png", _make_put(idx))

    secondary_server.add_raw_route(
        "GET",
        "/out/video.mp4",
        lambda _r: (200, {"Content-Type": "video/mp4"}, SAMPLE_MP4_BYTES),
    )

    submitted: list[dict[str, object]] = []

    def submit(req: RecordedRequest) -> tuple[int, dict[str, object]]:
        body = req.json()
        submitted.append(body)
        return 200, {
            "request_id": f"req-vid-{len(submitted)}",
            "model": body["model"],
            "status": "success",
            "outcome": {"video_url": f"{secondary_server.base_url}/out/video.mp4"},
        }

    mock_server.add_json_route("POST", "/api/v1/ie/requestqueue/apikey/requests", submit)
    creds = mock_server.make_credentials()

    with RequestQueueClient(creds, sleep_fn=lambda _: None) as rq:
        t2v = generate_text_to_video(
            creds,
            TextToVideoParams(
                prompt="Drone shot over mountains",
                model="wan3.0-video",
                resolution="1080p",
                duration_seconds=6,
            ),
            client=rq,
        )
        i2v = generate_image_to_video(
            creds,
            ImageToVideoParams(
                prompt="Smooth pan",
                model="veo-3.1-fast-generate-001",
                aspect_ratio="16:9",
                resolution="720p",
                duration_seconds=6,
            ),
            first_frame_bytes=first_png,
            last_frame_bytes=last_png,
            client=rq,
        )

    assert t2v.video_bytes == SAMPLE_MP4_BYTES
    assert i2v.video_bytes == SAMPLE_MP4_BYTES
    assert submitted[0]["payload"]["resolution"] == "1080P"  # type: ignore[index]
    first_sent = submitted[1]["payload"]["image"]  # type: ignore[index]
    last_sent = submitted[1]["payload"]["lastFrame"]  # type: ignore[index]
    assert uploaded_by_url[first_sent] == first_png
    assert uploaded_by_url[last_sent] == last_png


def test_generate_speech_and_enhance_prompt(
    mock_server: MockHttpServer,
    secondary_server: MockHttpServer,
) -> None:
    wav_data = make_wav_bytes(sample_rate=48000, channels=1, num_frames=120)
    secondary_server.add_raw_route(
        "GET",
        "/out/speech.wav",
        lambda _r: (200, {"Content-Type": "audio/wav"}, wav_data),
    )
    mock_server.add_json_route(
        "POST",
        "/api/v1/ie/requestqueue/apikey/requests",
        lambda _r: (
            200,
            {
                "request_id": "req-tts-1",
                "model": "inworld-tts-2",
                "status": "success",
                "outcome": {"audio_url": f"{secondary_server.base_url}/out/speech.wav"},
            },
        ),
    )
    mock_server.add_json_route(
        "POST",
        "/v1/chat/completions",
        lambda _r: (
            200,
            {
                "model": "deepseek-ai/DeepSeek-V3-0324",
                "choices": [{"message": {"role": "assistant", "content": "Direct enhanced"}}],
            },
        ),
    )
    mock_server.add_json_route(
        "POST",
        "/api/v1/ie/recommendation/autoroute",
        lambda _r: (
            200,
            {
                "model": "Qwen/Qwen3-235B",
                "message": {"role": "assistant", "content": "Router enhanced"},
                "routing_metadata": {"selected_model": "Qwen/Qwen3-235B"},
            },
        ),
    )

    creds = mock_server.make_credentials()
    with RequestQueueClient(creds, sleep_fn=lambda _: None) as rq, LlmClient(creds) as llm:
        speech = generate_speech(
            creds,
            TextToSpeechParams(text="Hello ComfyUI", model="inworld-tts-2"),
            client=rq,
        )
        direct = enhance_prompt(
            creds,
            PromptEnhancerParams(
                prompt="Cabin",
                target=DirectLlmTarget(
                    kind="direct", model=ModelId("deepseek-ai/DeepSeek-V3-0324")
                ),
                preset="photorealistic_image",
            ),
            llm_client=llm,
        )
        routed = enhance_prompt(
            creds,
            PromptEnhancerParams(
                prompt="Cabin",
                target=RouterTarget(kind="router", mode="cost"),
                preset="cinematic_video",
            ),
            llm_client=llm,
        )

    assert speech.waveform_np.shape == (1, 1, 120)
    assert speech.sample_rate == 48000
    assert direct.enhanced_prompt == "Direct enhanced"
    assert routed.enhanced_prompt == "Router enhanced"
    assert routed.selected_model == ModelId("Qwen/Qwen3-235B")
