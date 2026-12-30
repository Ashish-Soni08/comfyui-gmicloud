"""Framework-free orchestration services for all GMI Cloud modalities."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TypeVar

from comfyui_gmicloud.client import LlmClient, RequestQueueClient
from comfyui_gmicloud.credentials import GMICredentials, ModelId, PublicMediaUrl, RequestId
from comfyui_gmicloud.decoders import assert_never, extract_media_urls
from comfyui_gmicloud.errors import GMIProtocolError, GMIValidationError
from comfyui_gmicloud.media import (
    Float32Array,
    decode_audio_bytes,
    decode_images_to_numpy,
)
from comfyui_gmicloud.models import (
    DirectLlmTarget,
    ImageGenerationParams,
    ImageToVideoParams,
    PromptEnhancerParams,
    RouterTarget,
    TextToSpeechParams,
    TextToVideoParams,
    build_image_payload,
    build_image_to_video_payload,
    build_text_to_video_payload,
    build_tts_payload,
    resolve_system_prompt,
)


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


def _run_with_rq_client(
    credentials: GMICredentials,
    client: RequestQueueClient | None,
    fn: Callable[[RequestQueueClient], _T],
) -> _T:
    if client is not None:
        return fn(client)
    with RequestQueueClient(credentials) as managed:
        return fn(managed)


_T = TypeVar("_T")


def _run_with_llm_client(
    credentials: GMICredentials,
    llm_client: LlmClient | None,
    fn: Callable[[LlmClient], _T],
) -> _T:
    if llm_client is not None:
        return fn(llm_client)
    with LlmClient(credentials) as managed:
        return fn(managed)


def generate_image(
    credentials: GMICredentials,
    params: ImageGenerationParams,
    *,
    reference_image_bytes: Sequence[bytes] = (),
    client: RequestQueueClient | None = None,
    check_interrupted: Callable[[], None] | None = None,
) -> ImageGenerationResult:
    """Generate one or more images via GMI Cloud Request Queue and decode to float32 [B,H,W,C]."""

    def _execute(rq: RequestQueueClient) -> ImageGenerationResult:
        # Validate text/model inputs before uploading reference bytes to avoid wasted uploads.
        if not reference_image_bytes:
            model_id, payload = build_image_payload(params)
        else:
            # Validate static params first with placeholder URLs before hitting /upload-url.
            placeholder_urls = tuple(
                PublicMediaUrl(f"https://placeholder.invalid/ref_{i}.png")
                for i in range(len(reference_image_bytes))
            )
            build_image_payload(params, reference_image_urls=placeholder_urls)
            uploaded = tuple(rq.upload_bytes(raw, "png") for raw in reference_image_bytes)
            model_id, payload = build_image_payload(params, reference_image_urls=uploaded)

        job = rq.submit_and_wait(
            model_id,
            payload,
            poll_interval_seconds=2.0,
            max_wait_seconds=float(params.max_wait_seconds),
            check_interrupted=check_interrupted,
        )
        if job.outcome is None:
            raise GMIProtocolError(
                f"Image job {job.request_id} succeeded without an outcome payload."
            )
        urls = extract_media_urls(
            job.outcome,
            allow_insecure_http=credentials.allow_insecure_http,
        )
        raw_images = [rq.download_bytes(url) for url in urls]
        images_np = decode_images_to_numpy(raw_images)
        return ImageGenerationResult(
            images_np=images_np,
            image_urls=urls,
            request_id=job.request_id,
        )

    return _run_with_rq_client(credentials, client, _execute)


def generate_text_to_video(
    credentials: GMICredentials,
    params: TextToVideoParams,
    *,
    client: RequestQueueClient | None = None,
    check_interrupted: Callable[[], None] | None = None,
) -> VideoGenerationResult:
    """Generate a video from text via GMI Cloud Request Queue and download MP4 bytes."""
    model_id, payload = build_text_to_video_payload(params)

    def _execute(rq: RequestQueueClient) -> VideoGenerationResult:
        job = rq.submit_and_wait(
            model_id,
            payload,
            poll_interval_seconds=params.poll_interval_seconds,
            max_wait_seconds=float(params.max_wait_seconds),
            check_interrupted=check_interrupted,
        )
        if job.outcome is None:
            raise GMIProtocolError(
                f"Video job {job.request_id} succeeded without an outcome payload."
            )
        urls = extract_media_urls(
            job.outcome,
            allow_insecure_http=credentials.allow_insecure_http,
        )
        video_url = urls[0]
        video_bytes = rq.download_bytes(video_url)
        return VideoGenerationResult(
            video_bytes=video_bytes,
            video_url=video_url,
            request_id=job.request_id,
        )

    return _run_with_rq_client(credentials, client, _execute)


def generate_image_to_video(
    credentials: GMICredentials,
    params: ImageToVideoParams,
    *,
    first_frame_bytes: bytes,
    last_frame_bytes: bytes | None = None,
    client: RequestQueueClient | None = None,
    check_interrupted: Callable[[], None] | None = None,
) -> VideoGenerationResult:
    """Upload first_frame (and optional last_frame) via /upload-url, submit I2V, and download."""
    if not first_frame_bytes:
        raise GMIValidationError("first_frame_bytes must not be empty.")

    # Validate model constraints before spending upload round trips.
    build_image_to_video_payload(
        params,
        first_frame_url=PublicMediaUrl("https://placeholder.invalid/first.png"),
        last_frame_url=(
            PublicMediaUrl("https://placeholder.invalid/last.png")
            if last_frame_bytes is not None
            else None
        ),
    )

    def _execute(rq: RequestQueueClient) -> VideoGenerationResult:
        first_url = rq.upload_bytes(first_frame_bytes, "png")
        last_url = (
            rq.upload_bytes(last_frame_bytes, "png") if last_frame_bytes is not None else None
        )
        model_id, payload = build_image_to_video_payload(
            params,
            first_frame_url=first_url,
            last_frame_url=last_url,
        )
        job = rq.submit_and_wait(
            model_id,
            payload,
            poll_interval_seconds=params.poll_interval_seconds,
            max_wait_seconds=float(params.max_wait_seconds),
            check_interrupted=check_interrupted,
        )
        if job.outcome is None:
            raise GMIProtocolError(
                f"Image-to-video job {job.request_id} succeeded without an outcome payload."
            )
        urls = extract_media_urls(
            job.outcome,
            allow_insecure_http=credentials.allow_insecure_http,
        )
        video_url = urls[0]
        video_bytes = rq.download_bytes(video_url)
        return VideoGenerationResult(
            video_bytes=video_bytes,
            video_url=video_url,
            request_id=job.request_id,
        )

    return _run_with_rq_client(credentials, client, _execute)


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
        job = rq.submit_and_wait(
            model_id,
            payload,
            poll_interval_seconds=1.5,
            max_wait_seconds=float(params.max_wait_seconds),
            check_interrupted=check_interrupted,
        )
        if job.outcome is None:
            raise GMIProtocolError(
                f"TTS job {job.request_id} succeeded without an outcome payload."
            )
        urls = extract_media_urls(
            job.outcome,
            allow_insecure_http=credentials.allow_insecure_http,
        )
        audio_url = urls[0]
        audio_bytes = rq.download_bytes(audio_url)
        waveform_np, sample_rate = decode_audio_bytes(audio_bytes)
        return SpeechGenerationResult(
            waveform_np=waveform_np,
            sample_rate=sample_rate,
            audio_url=audio_url,
            request_id=job.request_id,
        )

    return _run_with_rq_client(credentials, client, _execute)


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
    if not 0.0 <= params.temperature <= 2.0:
        raise GMIValidationError("temperature must be between 0.0 and 2.0.")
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

    return _run_with_llm_client(credentials, llm_client, _execute)
