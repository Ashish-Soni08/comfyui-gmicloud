"""End-to-end orchestration tests for services.py against a real local HTTP server."""

from __future__ import annotations

import numpy as np

from comfyui_gmicloud.client import LlmClient, RequestQueueClient
from comfyui_gmicloud.credentials import ModelId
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


def test_generate_image_with_auto_uploaded_reference(
    mock_server: MockHttpServer,
    secondary_server: MockHttpServer,
) -> None:
    png_out = make_png_bytes(10, 8, color=(20, 200, 120))
    ref_in = make_png_bytes(6, 6, color=(255, 10, 10))
    captured_payload: dict[str, object] = {}

    mock_server.add_json_route(
        "POST",
        "/api/v1/ie/requestqueue/apikey/upload-url",
        lambda _req: (
            200,
            {
                "upload_url": f"{secondary_server.base_url}/up/ref.png",
                "public_url": f"{secondary_server.base_url}/pub/ref.png",
            },
        ),
    )
    secondary_server.add_raw_route(
        "PUT",
        "/up/ref.png",
        lambda req: (200, {}, b"") if req.body == ref_in else (400, {}, b"mismatch"),
    )
    secondary_server.add_raw_route(
        "GET",
        "/out/gen1.png",
        lambda _req: (200, {"Content-Type": "image/png"}, png_out),
    )

    def submit(req: RecordedRequest) -> tuple[int, dict[str, object]]:
        captured_payload.update(req.json()["payload"])
        return 200, {
            "request_id": "req-img-1",
            "model": "seedream-5.0-lite",
            "status": "success",
            "outcome": {
                "media_urls": [{"id": "0", "url": f"{secondary_server.base_url}/out/gen1.png"}]
            },
        }

    mock_server.add_json_route("POST", "/api/v1/ie/requestqueue/apikey/requests", submit)

    creds = mock_server.make_credentials()
    with RequestQueueClient(creds, sleep_fn=lambda _: None) as rq:
        res = generate_image(
            creds,
            ImageGenerationParams(prompt="Forest house", model="seedream-5.0-lite"),
            reference_image_bytes=(ref_in,),
            client=rq,
        )

    assert captured_payload["image"] == [f"{secondary_server.base_url}/pub/ref.png"]
    assert res.images_np.shape == (1, 8, 10, 3)
    assert res.images_np.dtype == np.float32
    assert res.request_id == "req-img-1"


def test_generate_text_to_video_and_image_to_video(
    mock_server: MockHttpServer,
    secondary_server: MockHttpServer,
) -> None:
    upload_counter = [0]

    def presign(_req: RecordedRequest) -> tuple[int, dict[str, object]]:
        upload_counter[0] += 1
        idx = upload_counter[0]
        return 200, {
            "upload_url": f"{secondary_server.base_url}/up/frame_{idx}.png",
            "public_url": f"{secondary_server.base_url}/pub/frame_{idx}.png",
        }

    mock_server.add_json_route("POST", "/api/v1/ie/requestqueue/apikey/upload-url", presign)
    secondary_server.add_raw_route("PUT", "/up/frame_1.png", lambda _r: (200, {}, b""))
    secondary_server.add_raw_route("PUT", "/up/frame_2.png", lambda _r: (200, {}, b""))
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
            first_frame_bytes=make_png_bytes(4, 4),
            last_frame_bytes=make_png_bytes(4, 4, color=(10, 20, 30)),
            client=rq,
        )

    assert t2v.video_bytes == SAMPLE_MP4_BYTES
    assert i2v.video_bytes == SAMPLE_MP4_BYTES
    assert submitted[0]["payload"]["resolution"] == "1080P"  # type: ignore[index]
    assert submitted[1]["payload"]["image"] == f"{secondary_server.base_url}/pub/frame_1.png"  # type: ignore[index]
    assert submitted[1]["payload"]["lastFrame"] == f"{secondary_server.base_url}/pub/frame_2.png"  # type: ignore[index]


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
