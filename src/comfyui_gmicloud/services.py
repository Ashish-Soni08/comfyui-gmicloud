"""Framework-free orchestration services for all GMI Cloud modalities."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, TypeVar

from comfyui_gmicloud.client import LlmClient, RequestQueueClient
from comfyui_gmicloud.credentials import GMICredentials, ModelId, PublicMediaUrl, RequestId
from comfyui_gmicloud.decoders import MediaType, assert_never, extract_media_urls
from comfyui_gmicloud.errors import GMIValidationError
from comfyui_gmicloud.media import Float32Array, decode_audio_bytes, decode_images_to_numpy
from comfyui_gmicloud.models import (
    DirectLlmTarget,
    ImageGenerationParams,
    PromptEnhancerParams,
    RouterTarget,
    TextToSpeechParams,
    VideoGenerationParams,
    build_tts_payload,
    finalize_image_request,
    finalize_video_request,
    prepare_image_request,
    prepare_video_request,
    resolve_system_prompt,
)

_MAX_IO_WORKERS = 4

_T = TypeVar("_T")
_U = TypeVar("_U")
_ClientT = TypeVar("_ClientT", RequestQueueClient, LlmClient)


@dataclass(frozen=True, slots=True)
class ImageGenerationResult:
    images_np: Float32Array
    image_urls: tuple[PublicMediaUrl, ...]
    request_id: RequestId


@dataclass(frozen=True, slots=True)
class VideoGenerationResult:
    video_bytes: bytes
    video_url: PublicMediaUrl
    request_id: RequestId


@dataclass(frozen=True, slots=True)
class SpeechGenerationResult:
    waveform_np: Float32Array
    sample_rate: int
    audio_url: PublicMediaUrl
    request_id: RequestId


@dataclass(frozen=True, slots=True)
class PromptEnhancementResult:
    enhanced_prompt: str
    selected_model: ModelId


def _with_client(
    client_cls: type[_ClientT],
    credentials: GMICredentials,
    client: _ClientT | None,
    fn: Callable[[_ClientT], _T],
) -> _T:
    if client is not None:
        return fn(client)
    with client_cls(credentials) as managed:
        return fn(managed)


def _map_bounded(fn: Callable[[_T], _U], items: Sequence[_T]) -> tuple[_U, ...]:
    if not items:
        return ()
    if len(items) == 1:
        return (fn(items[0]),)
    with ThreadPoolExecutor(max_workers=min(_MAX_IO_WORKERS, len(items))) as pool:
        return tuple(pool.map(fn, items))


def _submit_and_extract_urls(
    rq: RequestQueueClient,
    credentials: GMICredentials,
    model_id: ModelId,
    payload: Mapping[str, Any],
    *,
    poll_interval_seconds: float,
    max_wait_seconds: float,
    expected_type: MediaType,
    check_interrupted: Callable[[], None] | None,
) -> tuple[RequestId, tuple[PublicMediaUrl, ...]]:
    job = rq.submit_and_wait(
        model_id,
        payload,
        poll_interval_seconds=poll_interval_seconds,
        max_wait_seconds=max_wait_seconds,
        check_interrupted=check_interrupted,
    )
    urls = extract_media_urls(
        job.outcome,
        allow_insecure_http=credentials.allow_insecure_http,
        expected_type=expected_type,
    )
    return job.request_id, urls


def generate_image(
    credentials: GMICredentials,
    params: ImageGenerationParams,
    *,
    reference_image_bytes: Sequence[bytes] = (),
    client: RequestQueueClient | None = None,
    check_interrupted: Callable[[], None] | None = None,
) -> ImageGenerationResult:
    """Generate one or more images via GMI Cloud Request Queue and decode to float32 [B,H,W,C]."""
    prepared = prepare_image_request(params, num_reference_images=len(reference_image_bytes))

    def _execute(rq: RequestQueueClient) -> ImageGenerationResult:
        uploaded = _map_bounded(lambda raw: rq.upload_bytes(raw, "png"), reference_image_bytes)
        model_id, payload = finalize_image_request(prepared, reference_image_urls=uploaded)
        request_id, urls = _submit_and_extract_urls(
            rq,
            credentials,
            model_id,
            payload,
            poll_interval_seconds=2.0,
            max_wait_seconds=float(params.max_wait_seconds),
            expected_type="image",
            check_interrupted=check_interrupted,
        )
        raw_images = _map_bounded(rq.download_bytes, urls)
        images_np = decode_images_to_numpy(raw_images)
        return ImageGenerationResult(
            images_np=images_np,
            image_urls=urls,
            request_id=request_id,
        )

    return _with_client(RequestQueueClient, credentials, client, _execute)


def generate_text_to_video(
    credentials: GMICredentials,
    params: VideoGenerationParams,
    *,
    client: RequestQueueClient | None = None,
    check_interrupted: Callable[[], None] | None = None,
) -> VideoGenerationResult:
    """Generate a video from text via GMI Cloud Request Queue and download MP4 bytes."""
    prepared = prepare_video_request(params, mode="t2v")
    model_id, payload = finalize_video_request(prepared)

    def _execute(rq: RequestQueueClient) -> VideoGenerationResult:
        request_id, urls = _submit_and_extract_urls(
            rq,
            credentials,
            model_id,
            payload,
            poll_interval_seconds=params.poll_interval_seconds,
            max_wait_seconds=float(params.max_wait_seconds),
            expected_type="video",
            check_interrupted=check_interrupted,
        )
        video_url = urls[0]
        video_bytes = rq.download_bytes(video_url)
        return VideoGenerationResult(
            video_bytes=video_bytes,
            video_url=video_url,
            request_id=request_id,
        )

    return _with_client(RequestQueueClient, credentials, client, _execute)


def generate_image_to_video(
    credentials: GMICredentials,
    params: VideoGenerationParams,
    *,
    first_frame_bytes: bytes,
    last_frame_bytes: bytes | None = None,
    client: RequestQueueClient | None = None,
    check_interrupted: Callable[[], None] | None = None,
) -> VideoGenerationResult:
    """Upload first_frame (and optional last_frame) via /upload-url, submit I2V, and download."""
    if not first_frame_bytes:
        raise GMIValidationError("first_frame_bytes must not be empty.")
    if last_frame_bytes is not None and not last_frame_bytes:
        raise GMIValidationError("last_frame_bytes must not be empty when provided.")

    prepared = prepare_video_request(
        params,
        mode="i2v",
        has_first_frame=True,
        has_last_frame=last_frame_bytes is not None,
    )

    def _execute(rq: RequestQueueClient) -> VideoGenerationResult:
        frames = (
            (first_frame_bytes, last_frame_bytes)
            if last_frame_bytes is not None
            else (first_frame_bytes,)
        )
        uploaded = _map_bounded(lambda raw: rq.upload_bytes(raw, "png"), frames)
        first_url = uploaded[0]
        last_url = uploaded[1] if len(uploaded) > 1 else None
        model_id, payload = finalize_video_request(
            prepared,
            first_frame_url=first_url,
            last_frame_url=last_url,
        )
        request_id, urls = _submit_and_extract_urls(
            rq,
            credentials,
            model_id,
            payload,
            poll_interval_seconds=params.poll_interval_seconds,
            max_wait_seconds=float(params.max_wait_seconds),
            expected_type="video",
            check_interrupted=check_interrupted,
        )
        video_url = urls[0]
        video_bytes = rq.download_bytes(video_url)
        return VideoGenerationResult(
            video_bytes=video_bytes,
            video_url=video_url,
            request_id=request_id,
        )

    return _with_client(RequestQueueClient, credentials, client, _execute)


def generate_speech(
    credentials: GMICredentials,
    params: TextToSpeechParams,
    *,
    client: RequestQueueClient | None = None,
    check_interrupted: Callable[[], None] | None = None,
) -> SpeechGenerationResult:
    """Synthesize speech via GMI Cloud TTS models and decode into float32 [1, C, T]."""
    model_id, payload = build_tts_payload(params)

    def _execute(rq: RequestQueueClient) -> SpeechGenerationResult:
        request_id, urls = _submit_and_extract_urls(
            rq,
            credentials,
            model_id,
            payload,
            poll_interval_seconds=1.5,
            max_wait_seconds=float(params.max_wait_seconds),
            expected_type="audio",
            check_interrupted=check_interrupted,
        )
        audio_url = urls[0]
        audio_bytes = rq.download_bytes(audio_url)
        waveform_np, sample_rate = decode_audio_bytes(audio_bytes)
        return SpeechGenerationResult(
            waveform_np=waveform_np,
            sample_rate=sample_rate,
            audio_url=audio_url,
            request_id=request_id,
        )

    return _with_client(RequestQueueClient, credentials, client, _execute)


def enhance_prompt(
    credentials: GMICredentials,
    params: PromptEnhancerParams,
    *,
    llm_client: LlmClient | None = None,
) -> PromptEnhancementResult:
    """Enhance a ComfyUI prompt via direct GMI Cloud LLM or GMI Router (/autoroute)."""
    cleaned_prompt = params.prompt.strip()
    if not cleaned_prompt:
        raise GMIValidationError("prompt must not be empty.")
    if not math.isfinite(params.temperature) or not 0.0 <= params.temperature <= 2.0:
        raise GMIValidationError("temperature must be a finite number between 0.0 and 2.0.")
    if not 32 <= params.max_tokens <= 4096:
        raise GMIValidationError("max_tokens must be between 32 and 4096.")

    sys_prompt = resolve_system_prompt(params.preset, params.system_prompt)
    messages = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": cleaned_prompt},
    ]

    def _execute(client: LlmClient) -> PromptEnhancementResult:
        target = params.target
        if isinstance(target, DirectLlmTarget):
            res = client.chat_completion(
                target.model,
                messages,
                temperature=params.temperature,
                max_tokens=params.max_tokens,
            )
            return PromptEnhancementResult(
                enhanced_prompt=res.content,
                selected_model=res.model,
            )
        if isinstance(target, RouterTarget):
            res = client.autoroute(messages, mode=target.mode)
            return PromptEnhancementResult(
                enhanced_prompt=res.content,
                selected_model=res.model,
            )
        assert_never(target)

    return _with_client(LlmClient, credentials, llm_client, _execute)
