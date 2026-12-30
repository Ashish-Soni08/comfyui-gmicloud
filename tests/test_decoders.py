"""Tests for GMI Cloud boundary JSON decoders and media URL extraction."""

from __future__ import annotations

import pytest

from comfyui_gmicloud.credentials import ModelId, PublicMediaUrl, RequestId
from comfyui_gmicloud.decoders import (
    CancelledJob,
    FailedJob,
    PendingJob,
    SucceededJob,
    decode_autoroute_response,
    decode_chat_completion,
    decode_job_state,
    decode_llm_models,
    decode_request_queue_models,
    decode_upload_url_response,
    extract_media_urls,
)
from comfyui_gmicloud.errors import GMIProtocolError


@pytest.mark.parametrize("status", ["dispatched", "queued", "processing"])
def test_decode_pending_statuses(status: str) -> None:
    state = decode_job_state(
        {"request_id": "req-1", "model": "veo-3.1-fast-generate-001", "status": status}
    )
    assert isinstance(state, PendingJob)
    assert state.request_id == RequestId("req-1")
    assert state.status == status


def test_decode_succeeded_with_and_without_outcome() -> None:
    with_outcome = decode_job_state(
        {
            "request_id": "req-2",
            "model": "inworld-tts-2",
            "status": "success",
            "outcome": {"audio_url": "https://cdn.example.com/out.wav"},
        }
    )
    assert isinstance(with_outcome, SucceededJob)
    assert with_outcome.outcome == {"audio_url": "https://cdn.example.com/out.wav"}

    without_outcome = decode_job_state(
        {"request_id": "req-3", "model": "minimax-tts-speech-2.8-hd", "status": "success"}
    )
    assert isinstance(without_outcome, SucceededJob)
    assert without_outcome.outcome is None


def test_decode_failed_and_cancelled() -> None:
    failed = decode_job_state(
        {
            "request_id": "req-4",
            "model": "wan3.0-video",
            "status": "failed",
            "outcome": {"error": "Content moderation rejected prompt"},
        }
    )
    assert isinstance(failed, FailedJob)
    assert "moderation" in failed.error_message

    cancelled = decode_job_state(
        {"request_id": "req-5", "model": "wan3.0-video", "status": "cancelled"}
    )
    assert isinstance(cancelled, CancelledJob)


def test_decode_malformed_job_and_unsafe_request_id_raises_protocol_error() -> None:
    with pytest.raises(GMIProtocolError):
        decode_job_state(["not-a-dict"])
    with pytest.raises(GMIProtocolError):
        decode_job_state({"status": "queued", "model": "x"})
    with pytest.raises(GMIProtocolError):
        decode_job_state({"request_id": "r1", "model": "x", "status": "mystery"})
    with pytest.raises(GMIProtocolError):
        decode_job_state({"request_id": "r1", "model": "x", "status": "success", "outcome": "bad"})
    for bad_id in ("../../admin?x=1", "../secret", "a/b", "..", "."):
        with pytest.raises(GMIProtocolError, match="request_id"):
            decode_job_state({"request_id": bad_id, "model": "x", "status": "queued"})


@pytest.mark.parametrize(
    ("outcome", "expected"),
    [
        (
            {"media_urls": [{"id": "1", "url": "https://cdn.example.com/a.png"}]},
            (PublicMediaUrl("https://cdn.example.com/a.png"),),
        ),
        (
            {"media": [{"type": "audio", "url": "https://cdn.example.com/a.wav"}]},
            (PublicMediaUrl("https://cdn.example.com/a.wav"),),
        ),
        (
            {"video_url": "https://cdn.example.com/v.mp4", "thumbnail_image_url": "https://t"},
            (PublicMediaUrl("https://cdn.example.com/v.mp4"),),
        ),
        (
            {
                "audio_url": "https://cdn.example.com/same.wav",
                "media": [{"type": "audio", "url": "https://cdn.example.com/same.wav"}],
            },
            (PublicMediaUrl("https://cdn.example.com/same.wav"),),
        ),
        (
            {
                "image_url": "https://cdn.example.com/1.png",
                "image_urls": ["https://cdn.example.com/2.png"],
            },
            (
                PublicMediaUrl("https://cdn.example.com/1.png"),
                PublicMediaUrl("https://cdn.example.com/2.png"),
            ),
        ),
    ],
)
def test_extract_media_urls_all_documented_shapes(
    outcome: dict[str, object],
    expected: tuple[PublicMediaUrl, ...],
) -> None:
    assert extract_media_urls(outcome) == expected


def test_extract_media_urls_expected_type_prefers_primary_artifact_over_thumbnail() -> None:
    outcome = {
        "media": [
            {"type": "image", "url": "https://cdn.example.com/thumb.png"},
            {"type": "video", "url": "https://cdn.example.com/clip.mp4"},
        ]
    }
    assert extract_media_urls(outcome, expected_type="video") == (
        PublicMediaUrl("https://cdn.example.com/clip.mp4"),
    )


def test_extract_media_urls_rejects_empty_or_insecure() -> None:
    with pytest.raises(GMIProtocolError):
        extract_media_urls({})
    with pytest.raises(GMIProtocolError):
        extract_media_urls({"video_url": "http://insecure.example.com/v.mp4"})


def test_decode_upload_url_response() -> None:
    target = decode_upload_url_response(
        {
            "upload_url": "https://storage.googleapis.com/upload?sig=abc",
            "public_url": "https://storage.googleapis.com/bucket/img.png",
        }
    )
    assert target.upload_url.startswith("https://storage.googleapis.com/upload")
    assert target.public_url == PublicMediaUrl("https://storage.googleapis.com/bucket/img.png")


def test_decode_chat_and_autoroute_and_models() -> None:
    chat = decode_chat_completion(
        {
            "model": "deepseek-ai/DeepSeek-V3-0324",
            "choices": [{"message": {"role": "assistant", "content": "Enhanced shot description"}}],
        },
        fallback_model="fallback",
    )
    assert chat.content == "Enhanced shot description"
    assert chat.model == ModelId("deepseek-ai/DeepSeek-V3-0324")

    routed = decode_autoroute_response(
        {
            "model": "Qwen/Qwen3-235B",
            "message": {"role": "assistant", "content": "Routed shot description"},
            "routing_metadata": {
                "selected_model": "deepseek-ai/DeepSeek-V3-0324",
                "task_type": "creative_writing",
                "selected_mode": "balanced",
                "recommendation_id": "rec-9",
            },
        }
    )
    assert routed.content == "Routed shot description"
    assert routed.model == ModelId("deepseek-ai/DeepSeek-V3-0324")
    assert routed.selected_mode == "balanced"
    assert routed.recommendation_id == "rec-9"

    # Missing model in autoroute must fail with GMIProtocolError rather than fabricating a name.
    with pytest.raises(GMIProtocolError, match="model"):
        decode_autoroute_response({"message": {"role": "assistant", "content": "No model"}})

    rq_models = decode_request_queue_models(
        {"model_ids": ["veo-3.1-fast-generate-001", "wan3.0-video"]}
    )
    assert rq_models == (ModelId("veo-3.1-fast-generate-001"), ModelId("wan3.0-video"))

    llm_models = decode_llm_models(
        {
            "object": "list",
            "data": [
                {"id": "deepseek-ai/DeepSeek-V3-0324", "object": "model"},
                {"id": "", "object": "Qwen/Qwen3-32B"},
            ],
        }
    )
    assert llm_models == (
        ModelId("deepseek-ai/DeepSeek-V3-0324"),
        ModelId("Qwen/Qwen3-32B"),
    )
