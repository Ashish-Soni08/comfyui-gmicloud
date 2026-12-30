"""Declarative ModelSpec registry and pure payload builders for GMI Cloud model families."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from comfyui_gmicloud.client import RouterMode
from comfyui_gmicloud.credentials import ModelId, PublicMediaUrl
from comfyui_gmicloud.errors import GMIValidationError

IMAGE_MODEL_CHOICES: tuple[str, ...] = (
    "seedream-5.0-lite",
    "seedream-5.0-pro",
    "seedream-4-0-250828",
    "gpt-image-2-generate",
    "gemini-2.5-flash-image",
    "gemini-3-pro-image",
    "gemini-3.1-flash-image",
    "custom",
)

TEXT_TO_VIDEO_MODEL_CHOICES: tuple[str, ...] = (
    "veo-3.1-fast-generate-001",
    "veo-3.1-generate-001",
    "veo-3.1-lite-generate-001",
    "kling-3.0-turbo-t2v",
    "kling-v3-text-to-video",
    "wan3.0-video",
    "wan3.0-video-prime",
    "wan2.6-t2v",
    "custom",
)

IMAGE_TO_VIDEO_MODEL_CHOICES: tuple[str, ...] = (
    "veo-3.1-fast-generate-001",
    "veo-3.1-generate-001",
    "veo-3.1-lite-generate-001",
    "kling-3.0-turbo-i2v",
    "kling-v3-image-to-video",
    "wan3.0-video",
    "wan3.0-video-prime",
    "custom",
)

TTS_MODEL_CHOICES: tuple[str, ...] = (
    "inworld-tts-2",
    "inworld-tts-2-flash",
    "minimax-tts-speech-2.8-hd",
    "minimax-tts-speech-2.8-turbo",
    "minimax-tts-speech-2.6-hd",
    "minimax-tts-speech-2.6-turbo",
    "Chatterbox-tts",
    "custom",
)

ASPECT_OR_SIZE_CHOICES: tuple[str, ...] = (
    "1:1 (1024x1024)",
    "1:1 (2048x2048)",
    "16:9 (1920x1080)",
    "16:9 (2560x1440)",
    "9:16 (1080x1920)",
    "9:16 (1440x2560)",
    "4:5 (1664x2080)",
    "3:2 (1536x1024)",
    "2K",
    "3K",
)

IMAGE_QUALITY_CHOICES: tuple[str, ...] = ("medium", "low", "high")
T2V_ASPECT_RATIO_CHOICES: tuple[str, ...] = ("16:9", "9:16", "1:1", "4:3", "3:4")
I2V_ASPECT_RATIO_CHOICES: tuple[str, ...] = ("adaptive", "16:9", "9:16", "1:1")
VIDEO_RESOLUTION_CHOICES: tuple[str, ...] = ("720p", "1080p", "4k", "480p")
TTS_EMOTION_CHOICES: tuple[str, ...] = (
    "auto",
    "calm",
    "happy",
    "sad",
    "angry",
    "fearful",
    "disgusted",
    "surprised",
)
TTS_AUDIO_FORMAT_CHOICES: tuple[str, ...] = ("wav", "mp3", "flac")
PROMPT_PRESET_CHOICES: tuple[str, ...] = (
    "cinematic_video",
    "photorealistic_image",
    "illustration_style",
    "narration_script",
    "custom_system_prompt",
)
ROUTING_MODE_CHOICES: tuple[str, ...] = (
    "direct_model",
    "gmi_router_balanced",
    "gmi_router_quality",
    "gmi_router_cost",
)

DEFAULT_LLM_MODEL = "deepseek-ai/DeepSeek-V3-0324"

PROMPT_PRESET_SYSTEM_PROMPTS: Mapping[str, str] = {
    "cinematic_video": (
        "You are an expert director of photography writing prompts for AI video generation. "
        "Expand the user's idea into a vivid, single-paragraph visual shot description specifying "
        "subject motion, camera movement, lens framing, lighting, atmosphere, and color palette. "
        "Return only the enhanced prompt text with no preamble or bullet lists."
    ),
    "photorealistic_image": (
        "You are an expert commercial photographer writing prompts for AI image generation. "
        "Expand the user's idea into a crisp, photorealistic single-paragraph prompt describing "
        "subject details, composition, lens, natural lighting, textures, and depth of field. "
        "Return only the enhanced prompt text with no preamble or bullet lists."
    ),
    "illustration_style": (
        "You are a senior concept artist writing prompts for stylized digital illustration. "
        "Expand the user's idea into an evocative single-paragraph art direction prompt covering "
        "character/environment design, brushwork or rendering medium, color harmony, and mood. "
        "Return only the enhanced prompt text with no preamble or bullet lists."
    ),
    "narration_script": (
        "You are a concise voiceover scriptwriter. Rewrite the user's idea into natural, "
        "spoken-word narration ready for text-to-speech synthesis, with clean punctuation and "
        "rhythm. Return only the spoken narration text with no stage directions or quotes."
    ),
}

_ASPECT_SIZE_TABLE: Mapping[str, tuple[str, str]] = {
    "1:1 (1024x1024)": ("1024x1024", "1:1"),
    "1:1 (2048x2048)": ("2048x2048", "1:1"),
    "16:9 (1920x1080)": ("1920x1080", "16:9"),
    "16:9 (2560x1440)": ("2560x1440", "16:9"),
    "9:16 (1080x1920)": ("1080x1920", "9:16"),
    "9:16 (1440x2560)": ("1440x2560", "9:16"),
    "4:5 (1664x2080)": ("1664x2080", "4:5"),
    "3:2 (1536x1024)": ("1536x1024", "3:2"),
    "2K": ("2K", "1:1"),
    "3K": ("3K", "1:1"),
}

_KLING_V3_MODE_MAP: Mapping[str, str] = {
    "720p": "std",
    "1080p": "pro",
    "4k": "4k",
}

_WAN3_RESOLUTION_MAP: Mapping[str, str] = {
    "480p": "480P",
    "720p": "720P",
    "1080p": "1080P",
}

_WAN26_SIZE_MAP: Mapping[tuple[str, str], str] = {
    ("16:9", "1080p"): "1920*1080",
    ("16:9", "720p"): "1280*720",
    ("9:16", "1080p"): "1080*1920",
    ("9:16", "720p"): "720*1280",
    ("1:1", "1080p"): "1440*1440",
    ("1:1", "720p"): "960*960",
    ("4:3", "720p"): "1088*832",
    ("3:4", "720p"): "832*1088",
}

_MINIMAX_SUPPORTED_SAMPLE_RATES = frozenset({8000, 16000, 22050, 24000, 32000, 44100})


def parse_extra_params_json(raw: str) -> dict[str, Any]:
    """Parse and validate a ComfyUI extra_params_json widget string into a dict."""
    cleaned = raw.strip()
    if not cleaned:
        return {}
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise GMIValidationError(f"extra_params_json is not valid JSON: {exc.msg}") from exc
    if not isinstance(parsed, dict):
        raise GMIValidationError(
            f"extra_params_json must be a JSON object, got {type(parsed).__name__}."
        )
    return parsed


def resolve_model_id(selected: str, custom_model_id: str = "") -> ModelId:
    """Resolve either a curated model ID or a custom model ID."""
    if selected == "custom":
        cleaned = custom_model_id.strip()
        if not cleaned:
            raise GMIValidationError(
                "custom_model_id must be provided when model is set to 'custom'."
            )
        return ModelId(cleaned)
    cleaned_selected = selected.strip()
    if not cleaned_selected:
        raise GMIValidationError("model must not be empty.")
    return ModelId(cleaned_selected)


def _require_non_empty_text(value: str, *, field_name: str) -> str:
    cleaned = value.strip()
    if not cleaned:
        raise GMIValidationError(f"{field_name} must not be empty.")
    return cleaned


def _parse_aspect_or_size(aspect_or_size: str) -> tuple[str, str]:
    mapped = _ASPECT_SIZE_TABLE.get(aspect_or_size)
    if mapped is not None:
        return mapped
    cleaned = aspect_or_size.strip()
    if not cleaned:
        raise GMIValidationError("aspect_or_size must not be empty.")
    if ":" in cleaned and "x" not in cleaned:
        return ("1024x1024", cleaned)
    return (cleaned, "1:1")


@dataclass(frozen=True, slots=True)
class ImageGenerationParams:
    prompt: str
    model: str = "seedream-5.0-lite"
    aspect_or_size: str = "1:1 (2048x2048)"
    num_images: int = 1
    quality: str = "medium"
    seed: int = -1
    watermark: bool = False
    custom_model_id: str = ""
    extra_params_json: str = "{}"
    max_wait_seconds: int = 180


@dataclass(frozen=True, slots=True)
class TextToVideoParams:
    prompt: str
    model: str = "veo-3.1-fast-generate-001"
    aspect_ratio: str = "16:9"
    resolution: str = "720p"
    duration_seconds: int = 6
    negative_prompt: str = ""
    generate_audio: bool = True
    seed: int = -1
    custom_model_id: str = ""
    extra_params_json: str = "{}"
    poll_interval_seconds: float = 3.0
    max_wait_seconds: int = 600


@dataclass(frozen=True, slots=True)
class ImageToVideoParams:
    prompt: str = ""
    model: str = "veo-3.1-fast-generate-001"
    aspect_ratio: str = "adaptive"
    resolution: str = "720p"
    duration_seconds: int = 6
    negative_prompt: str = ""
    generate_audio: bool = True
    seed: int = -1
    custom_model_id: str = ""
    extra_params_json: str = "{}"
    poll_interval_seconds: float = 3.0
    max_wait_seconds: int = 600


@dataclass(frozen=True, slots=True)
class TextToSpeechParams:
    text: str
    model: str = "inworld-tts-2"
    voice_id: str = "Dennis"
    speaking_rate: float = 1.0
    emotion: str = "auto"
    audio_format: str = "wav"
    sample_rate: int = 48000
    custom_model_id: str = ""
    extra_params_json: str = "{}"
    max_wait_seconds: int = 120


@dataclass(frozen=True, slots=True)
class DirectLlmTarget:
    kind: Literal["direct"]
    model: ModelId


@dataclass(frozen=True, slots=True)
class RouterTarget:
    kind: Literal["router"]
    mode: RouterMode


PromptEnhancerTarget = DirectLlmTarget | RouterTarget


@dataclass(frozen=True, slots=True)
class PromptEnhancerParams:
    prompt: str
    target: PromptEnhancerTarget
    preset: str = "cinematic_video"
    system_prompt: str = ""
    temperature: float = 0.7
    max_tokens: int = 512


def build_prompt_enhancer_target(routing_mode: str, model: str) -> PromptEnhancerTarget:
    """Parse widget routing_mode + model into a validated discriminated union target."""
    if routing_mode == "direct_model":
        cleaned_model = _require_non_empty_text(model, field_name="model")
        return DirectLlmTarget(kind="direct", model=ModelId(cleaned_model))
    if routing_mode == "gmi_router_balanced":
        return RouterTarget(kind="router", mode="balanced")
    if routing_mode == "gmi_router_quality":
        return RouterTarget(kind="router", mode="quality")
    if routing_mode == "gmi_router_cost":
        return RouterTarget(kind="router", mode="cost")
    raise GMIValidationError(f"Unsupported routing_mode: {routing_mode!r}")


def resolve_system_prompt(preset: str, custom_system_prompt: str = "") -> str:
    """Resolve the system prompt for a preset or custom_system_prompt."""
    if preset == "custom_system_prompt":
        return _require_non_empty_text(
            custom_system_prompt,
            field_name="system_prompt",
        )
    resolved = PROMPT_PRESET_SYSTEM_PROMPTS.get(preset)
    if resolved is None:
        raise GMIValidationError(f"Unsupported prompt enhancer preset: {preset!r}")
    return resolved


# --- Image payload adapters ---

ImageAdapter = Callable[
    [ModelId, ImageGenerationParams, Sequence[PublicMediaUrl]],
    dict[str, Any],
]


def _seedream5_image_adapter(
    model_id: ModelId,
    params: ImageGenerationParams,
    ref_urls: Sequence[PublicMediaUrl],
) -> dict[str, Any]:
    if len(ref_urls) > 14:
        raise GMIValidationError(f"{model_id} supports at most 14 reference images.")
    size, _ = _parse_aspect_or_size(params.aspect_or_size)
    payload: dict[str, Any] = {
        "prompt": _require_non_empty_text(params.prompt, field_name="prompt"),
        "size": size,
        "output_format": "png",
        "max_images": params.num_images,
        "watermark": params.watermark,
    }
    if ref_urls:
        payload["image"] = [str(u) for u in ref_urls]
    return payload


def _seedream4_image_adapter(
    model_id: ModelId,
    params: ImageGenerationParams,
    ref_urls: Sequence[PublicMediaUrl],
) -> dict[str, Any]:
    if len(ref_urls) > 10:
        raise GMIValidationError(f"{model_id} supports at most 10 reference images.")
    size, _ = _parse_aspect_or_size(params.aspect_or_size)
    payload: dict[str, Any] = {
        "prompt": _require_non_empty_text(params.prompt, field_name="prompt"),
        "size": size,
        "max_images": params.num_images,
        "seed": params.seed,
        "watermark": params.watermark,
    }
    if ref_urls:
        payload["image"] = [str(u) for u in ref_urls]
    return payload


def _gpt_image2_adapter(
    model_id: ModelId,
    params: ImageGenerationParams,
    ref_urls: Sequence[PublicMediaUrl],
) -> dict[str, Any]:
    if ref_urls:
        raise GMIValidationError(
            f"{model_id} is text-only and does not accept reference images. "
            "Use model='custom' with custom_model_id='gpt-image-2-edit' for image edits."
        )
    if params.quality not in IMAGE_QUALITY_CHOICES:
        raise GMIValidationError(
            f"{model_id} quality must be one of {IMAGE_QUALITY_CHOICES}, got {params.quality!r}."
        )
    size, _ = _parse_aspect_or_size(params.aspect_or_size)
    if size in ("2K", "3K"):
        size = "1024x1024"
    return {
        "prompt": _require_non_empty_text(params.prompt, field_name="prompt"),
        "size": size,
        "quality": params.quality,
        "output_format": "png",
        "n": params.num_images,
    }


def _gemini_image_adapter(
    model_id: ModelId,
    params: ImageGenerationParams,
    ref_urls: Sequence[PublicMediaUrl],
) -> dict[str, Any]:
    if len(ref_urls) > 3:
        raise GMIValidationError(f"{model_id} supports at most 3 reference images.")
    _, aspect_ratio = _parse_aspect_or_size(params.aspect_or_size)
    payload: dict[str, Any] = {
        "prompt": _require_non_empty_text(params.prompt, field_name="prompt"),
        "aspect_ratio": aspect_ratio,
    }
    if ref_urls:
        payload["image"] = [str(u) for u in ref_urls]
    return payload


def _passthrough_image_adapter(
    _model_id: ModelId,
    params: ImageGenerationParams,
    ref_urls: Sequence[PublicMediaUrl],
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "prompt": _require_non_empty_text(params.prompt, field_name="prompt"),
    }
    if ref_urls:
        payload["image"] = [str(u) for u in ref_urls]
    return payload


@dataclass(frozen=True, slots=True)
class ImageModelSpec:
    model_id: str
    adapter: ImageAdapter


IMAGE_MODEL_REGISTRY: Mapping[str, ImageModelSpec] = {
    "seedream-5.0-lite": ImageModelSpec("seedream-5.0-lite", _seedream5_image_adapter),
    "seedream-5.0-pro": ImageModelSpec("seedream-5.0-pro", _seedream5_image_adapter),
    "seedream-4-0-250828": ImageModelSpec("seedream-4-0-250828", _seedream4_image_adapter),
    "gpt-image-2-generate": ImageModelSpec("gpt-image-2-generate", _gpt_image2_adapter),
    "gemini-2.5-flash-image": ImageModelSpec("gemini-2.5-flash-image", _gemini_image_adapter),
    "gemini-3-pro-image": ImageModelSpec("gemini-3-pro-image", _gemini_image_adapter),
    "gemini-3.1-flash-image": ImageModelSpec("gemini-3.1-flash-image", _gemini_image_adapter),
}


def build_image_payload(
    params: ImageGenerationParams,
    *,
    reference_image_urls: Sequence[PublicMediaUrl] = (),
) -> tuple[ModelId, dict[str, Any]]:
    """Build (model_id, payload) for a GMI Cloud Image Generation request."""
    if not 1 <= params.num_images <= 4:
        raise GMIValidationError("num_images must be between 1 and 4.")
    model_id = resolve_model_id(params.model, params.custom_model_id)
    extra = parse_extra_params_json(params.extra_params_json)

    spec = IMAGE_MODEL_REGISTRY.get(str(model_id))
    adapter = spec.adapter if spec is not None else _passthrough_image_adapter
    payload = adapter(model_id, params, reference_image_urls)
    payload.update(extra)
    return model_id, payload


# --- Video payload adapters ---

VideoAdapter = Callable[
    [
        ModelId,
        str,
        str,
        str,
        int,
        str,
        bool,
        int,
        PublicMediaUrl | None,
        PublicMediaUrl | None,
    ],
    dict[str, Any],
]


def _veo31_video_adapter(
    model_id: ModelId,
    prompt: str,
    aspect_ratio: str,
    resolution: str,
    duration_seconds: int,
    negative_prompt: str,
    generate_audio: bool,
    seed: int,
    first_frame_url: PublicMediaUrl | None,
    last_frame_url: PublicMediaUrl | None,
) -> dict[str, Any]:
    cleaned_prompt = _require_non_empty_text(prompt, field_name="prompt")
    if duration_seconds not in (4, 6, 8):
        raise GMIValidationError(
            f"{model_id} supports duration_seconds of 4, 6, or 8 (got {duration_seconds})."
        )
    if resolution == "4k" and str(model_id) == "veo-3.1-lite-generate-001":
        raise GMIValidationError(
            "veo-3.1-lite-generate-001 does not support 4k resolution; use 720p or 1080p."
        )
    if resolution not in ("720p", "1080p", "4k"):
        raise GMIValidationError(
            f"{model_id} supports resolutions 720p, 1080p, or 4k (got {resolution!r})."
        )
    if aspect_ratio not in ("16:9", "9:16", "adaptive"):
        raise GMIValidationError(
            f"{model_id} supports aspect_ratio 16:9 or 9:16 (got {aspect_ratio!r})."
        )

    payload: dict[str, Any] = {
        "prompt": cleaned_prompt,
        "durationSeconds": duration_seconds,
        "resolution": resolution,
        "generateAudio": generate_audio,
    }
    if aspect_ratio != "adaptive":
        payload["aspectRatio"] = aspect_ratio
    elif first_frame_url is None:
        payload["aspectRatio"] = "16:9"
    if negative_prompt.strip():
        payload["negativePrompt"] = negative_prompt.strip()
    if seed >= 0:
        payload["seed"] = seed
    if first_frame_url is not None:
        payload["image"] = str(first_frame_url)
    if last_frame_url is not None:
        payload["lastFrame"] = str(last_frame_url)
    return payload


def _kling_turbo_video_adapter(
    model_id: ModelId,
    prompt: str,
    aspect_ratio: str,
    resolution: str,
    duration_seconds: int,
    negative_prompt: str,
    generate_audio: bool,
    seed: int,
    first_frame_url: PublicMediaUrl | None,
    last_frame_url: PublicMediaUrl | None,
) -> dict[str, Any]:
    del negative_prompt, generate_audio, seed
    if not 3 <= duration_seconds <= 15:
        raise GMIValidationError(
            f"{model_id} supports duration_seconds between 3 and 15 (got {duration_seconds})."
        )
    if resolution not in ("720p", "1080p"):
        raise GMIValidationError(
            f"{model_id} supports resolutions 720p or 1080p (got {resolution!r})."
        )

    is_i2v = first_frame_url is not None or str(model_id).endswith("-i2v")
    payload: dict[str, Any] = {
        "duration": str(duration_seconds),
        "resolution": resolution,
    }

    if is_i2v:
        if first_frame_url is None:
            raise GMIValidationError(f"{model_id} requires a first_frame image.")
        if last_frame_url is not None:
            raise GMIValidationError(
                f"{model_id} does not support last_frame; use kling-v3-image-to-video, "
                "veo-3.1-*, or wan3.0-video for start+end frame interpolation."
            )
        payload["first_frame"] = str(first_frame_url)
        if prompt.strip():
            payload["prompt"] = prompt.strip()
    else:
        payload["prompt"] = _require_non_empty_text(prompt, field_name="prompt")
        if aspect_ratio not in ("16:9", "9:16", "1:1"):
            raise GMIValidationError(
                f"{model_id} supports aspect_ratio 16:9, 9:16, or 1:1 (got {aspect_ratio!r})."
            )
        payload["aspect_ratio"] = aspect_ratio

    return payload


def _kling_v3_video_adapter(
    model_id: ModelId,
    prompt: str,
    aspect_ratio: str,
    resolution: str,
    duration_seconds: int,
    negative_prompt: str,
    generate_audio: bool,
    seed: int,
    first_frame_url: PublicMediaUrl | None,
    last_frame_url: PublicMediaUrl | None,
) -> dict[str, Any]:
    del seed
    if not 3 <= duration_seconds <= 15:
        raise GMIValidationError(
            f"{model_id} supports duration_seconds between 3 and 15 (got {duration_seconds})."
        )
    mode = _KLING_V3_MODE_MAP.get(resolution)
    if mode is None:
        raise GMIValidationError(
            f"{model_id} supports resolutions 720p, 1080p, or 4k (got {resolution!r})."
        )

    is_i2v = first_frame_url is not None or "image-to-video" in str(model_id)
    payload: dict[str, Any] = {
        "prompt": _require_non_empty_text(prompt, field_name="prompt"),
        "duration": str(duration_seconds),
        "mode": mode,
        "sound": "on" if generate_audio else "off",
    }
    if negative_prompt.strip():
        payload["negative_prompt"] = negative_prompt.strip()

    if is_i2v:
        if first_frame_url is None:
            raise GMIValidationError(f"{model_id} requires a first_frame image.")
        payload["image"] = str(first_frame_url)
        if last_frame_url is not None:
            payload["image_tail"] = str(last_frame_url)
    else:
        if aspect_ratio not in ("16:9", "9:16", "1:1"):
            raise GMIValidationError(
                f"{model_id} supports aspect_ratio 16:9, 9:16, or 1:1 (got {aspect_ratio!r})."
            )
        payload["aspect_ratio"] = aspect_ratio

    return payload


def _wan3_video_adapter(
    model_id: ModelId,
    prompt: str,
    aspect_ratio: str,
    resolution: str,
    duration_seconds: int,
    negative_prompt: str,
    generate_audio: bool,
    seed: int,
    first_frame_url: PublicMediaUrl | None,
    last_frame_url: PublicMediaUrl | None,
) -> dict[str, Any]:
    del generate_audio
    if not 2 <= duration_seconds <= 30:
        raise GMIValidationError(
            f"{model_id} supports duration_seconds between 2 and 30 (got {duration_seconds})."
        )
    mapped_res = _WAN3_RESOLUTION_MAP.get(resolution)
    if mapped_res is None:
        raise GMIValidationError(
            f"{model_id} supports resolutions 480p, 720p, or 1080p (got {resolution!r})."
        )
    if aspect_ratio not in ("16:9", "9:16", "1:1", "4:3", "3:4", "adaptive"):
        raise GMIValidationError(f"{model_id} does not support aspect_ratio {aspect_ratio!r}.")

    payload: dict[str, Any] = {
        "prompt": _require_non_empty_text(prompt, field_name="prompt"),
        "resolution": mapped_res,
        "ratio": aspect_ratio,
        "duration": duration_seconds,
        "prompt_extend": True,
        "watermark": False,
    }
    if negative_prompt.strip():
        payload["negative_prompt"] = negative_prompt.strip()
    if seed >= 0:
        payload["seed"] = seed
    if first_frame_url is not None:
        payload["first_frame"] = str(first_frame_url)
    if last_frame_url is not None:
        payload["last_frame"] = str(last_frame_url)
    return payload


def _wan26_t2v_adapter(
    model_id: ModelId,
    prompt: str,
    aspect_ratio: str,
    resolution: str,
    duration_seconds: int,
    negative_prompt: str,
    generate_audio: bool,
    seed: int,
    first_frame_url: PublicMediaUrl | None,
    last_frame_url: PublicMediaUrl | None,
) -> dict[str, Any]:
    if first_frame_url is not None or last_frame_url is not None:
        raise GMIValidationError(f"{model_id} is text-to-video only.")
    if duration_seconds not in (5, 10, 15):
        raise GMIValidationError(
            f"{model_id} supports duration_seconds of 5, 10, or 15 (got {duration_seconds})."
        )
    size = _WAN26_SIZE_MAP.get((aspect_ratio, resolution))
    if size is None:
        raise GMIValidationError(
            f"{model_id} does not support aspect_ratio={aspect_ratio!r} "
            f"at resolution={resolution!r}."
        )
    payload: dict[str, Any] = {
        "prompt": _require_non_empty_text(prompt, field_name="prompt"),
        "size": size,
        "duration": duration_seconds,
        "audio": generate_audio,
        "prompt_extend": True,
        "watermark": False,
    }
    if negative_prompt.strip():
        payload["negative_prompt"] = negative_prompt.strip()
    if seed >= 0:
        payload["seed"] = seed
    return payload


def _passthrough_video_adapter(
    _model_id: ModelId,
    prompt: str,
    aspect_ratio: str,
    resolution: str,
    duration_seconds: int,
    negative_prompt: str,
    generate_audio: bool,
    seed: int,
    first_frame_url: PublicMediaUrl | None,
    last_frame_url: PublicMediaUrl | None,
) -> dict[str, Any]:
    del aspect_ratio, resolution, duration_seconds, negative_prompt, generate_audio, seed
    payload: dict[str, Any] = {}
    if prompt.strip():
        payload["prompt"] = prompt.strip()
    elif first_frame_url is None:
        raise GMIValidationError("prompt must not be empty for text-to-video generation.")
    if first_frame_url is not None:
        payload["image"] = str(first_frame_url)
    if last_frame_url is not None:
        payload["last_frame"] = str(last_frame_url)
    return payload


@dataclass(frozen=True, slots=True)
class VideoModelSpec:
    model_id: str
    adapter: VideoAdapter
    supports_t2v: bool
    supports_i2v: bool


VIDEO_MODEL_REGISTRY: Mapping[str, VideoModelSpec] = {
    "veo-3.1-fast-generate-001": VideoModelSpec(
        "veo-3.1-fast-generate-001", _veo31_video_adapter, True, True
    ),
    "veo-3.1-generate-001": VideoModelSpec(
        "veo-3.1-generate-001", _veo31_video_adapter, True, True
    ),
    "veo-3.1-lite-generate-001": VideoModelSpec(
        "veo-3.1-lite-generate-001", _veo31_video_adapter, True, True
    ),
    "kling-3.0-turbo-t2v": VideoModelSpec(
        "kling-3.0-turbo-t2v", _kling_turbo_video_adapter, True, False
    ),
    "kling-3.0-turbo-i2v": VideoModelSpec(
        "kling-3.0-turbo-i2v", _kling_turbo_video_adapter, False, True
    ),
    "kling-v3-text-to-video": VideoModelSpec(
        "kling-v3-text-to-video", _kling_v3_video_adapter, True, False
    ),
    "kling-v3-image-to-video": VideoModelSpec(
        "kling-v3-image-to-video", _kling_v3_video_adapter, False, True
    ),
    "wan3.0-video": VideoModelSpec("wan3.0-video", _wan3_video_adapter, True, True),
    "wan3.0-video-prime": VideoModelSpec("wan3.0-video-prime", _wan3_video_adapter, True, True),
    "wan2.6-t2v": VideoModelSpec("wan2.6-t2v", _wan26_t2v_adapter, True, False),
}


def build_text_to_video_payload(params: TextToVideoParams) -> tuple[ModelId, dict[str, Any]]:
    """Build (model_id, payload) for a GMI Cloud Text-to-Video request."""
    model_id = resolve_model_id(params.model, params.custom_model_id)
    extra = parse_extra_params_json(params.extra_params_json)

    spec = VIDEO_MODEL_REGISTRY.get(str(model_id))
    if spec is not None and not spec.supports_t2v:
        raise GMIValidationError(
            f"{model_id} is an image-to-video model; use GMICloudImageToVideo instead."
        )
    adapter = spec.adapter if spec is not None else _passthrough_video_adapter
    payload = adapter(
        model_id,
        params.prompt,
        params.aspect_ratio,
        params.resolution,
        params.duration_seconds,
        params.negative_prompt,
        params.generate_audio,
        params.seed,
        None,
        None,
    )
    payload.update(extra)
    return model_id, payload


def build_image_to_video_payload(
    params: ImageToVideoParams,
    *,
    first_frame_url: PublicMediaUrl,
    last_frame_url: PublicMediaUrl | None = None,
) -> tuple[ModelId, dict[str, Any]]:
    """Build (model_id, payload) for a GMI Cloud Image-to-Video request."""
    model_id = resolve_model_id(params.model, params.custom_model_id)
    extra = parse_extra_params_json(params.extra_params_json)

    spec = VIDEO_MODEL_REGISTRY.get(str(model_id))
    if spec is not None and not spec.supports_i2v:
        raise GMIValidationError(
            f"{model_id} is a text-to-video model; use GMICloudTextToVideo instead."
        )
    adapter = spec.adapter if spec is not None else _passthrough_video_adapter
    payload = adapter(
        model_id,
        params.prompt,
        params.aspect_ratio,
        params.resolution,
        params.duration_seconds,
        params.negative_prompt,
        params.generate_audio,
        params.seed,
        first_frame_url,
        last_frame_url,
    )
    payload.update(extra)
    return model_id, payload


# --- Audio / TTS payload adapters ---

TtsAdapter = Callable[[ModelId, TextToSpeechParams], dict[str, Any]]


def _inworld_tts_adapter(_model_id: ModelId, params: TextToSpeechParams) -> dict[str, Any]:
    if params.audio_format not in TTS_AUDIO_FORMAT_CHOICES:
        raise GMIValidationError(
            f"audio_format must be one of {TTS_AUDIO_FORMAT_CHOICES}, got {params.audio_format!r}."
        )
    if not 0.5 <= params.speaking_rate <= 2.0:
        raise GMIValidationError("speaking_rate must be between 0.5 and 2.0.")
    voice_id = params.voice_id.strip() or "Dennis"
    return {
        "text": _require_non_empty_text(params.text, field_name="text"),
        "voice_id": voice_id,
        "audio_encoding": params.audio_format.upper(),
        "sample_rate_hertz": params.sample_rate,
        "speaking_rate": params.speaking_rate,
    }


def _minimax_tts_adapter(_model_id: ModelId, params: TextToSpeechParams) -> dict[str, Any]:
    if params.emotion not in TTS_EMOTION_CHOICES:
        raise GMIValidationError(
            f"emotion must be one of {TTS_EMOTION_CHOICES}, got {params.emotion!r}."
        )
    if not 0.5 <= params.speaking_rate <= 2.0:
        raise GMIValidationError("speaking_rate must be between 0.5 and 2.0.")
    # MiniMax supports mp3 and flac; map default 'wav' cleanly to 'mp3'.
    fmt = "mp3" if params.audio_format == "wav" else params.audio_format
    if fmt not in ("mp3", "flac"):
        raise GMIValidationError(f"MiniMax TTS supports format mp3 or flac, got {fmt!r}.")
    sr = params.sample_rate if params.sample_rate in _MINIMAX_SUPPORTED_SAMPLE_RATES else 32000
    voice_id = params.voice_id.strip() or "English_expressive_narrator"
    return {
        "text": _require_non_empty_text(params.text, field_name="text"),
        "voice_id": voice_id,
        "speed": params.speaking_rate,
        "emotion": params.emotion,
        "format": fmt,
        "audio_sample_rate": str(sr),
        "channel": "2",
    }


def _chatterbox_tts_adapter(_model_id: ModelId, params: TextToSpeechParams) -> dict[str, Any]:
    voice_uuid = _require_non_empty_text(params.voice_id, field_name="voice_id (voice_uuid)")
    out_fmt = "wav" if params.audio_format == "flac" else params.audio_format
    if out_fmt not in ("wav", "mp3"):
        raise GMIValidationError(
            f"Chatterbox-tts supports output_format wav or mp3, got {out_fmt!r}."
        )
    return {
        "data": _require_non_empty_text(params.text, field_name="text"),
        "voice_uuid": voice_uuid,
        "output_format": out_fmt,
        "sample_rate": params.sample_rate,
    }


def _passthrough_tts_adapter(_model_id: ModelId, params: TextToSpeechParams) -> dict[str, Any]:
    return {
        "text": _require_non_empty_text(params.text, field_name="text"),
    }


@dataclass(frozen=True, slots=True)
class TtsModelSpec:
    model_id: str
    adapter: TtsAdapter


TTS_MODEL_REGISTRY: Mapping[str, TtsModelSpec] = {
    "inworld-tts-2": TtsModelSpec("inworld-tts-2", _inworld_tts_adapter),
    "inworld-tts-2-flash": TtsModelSpec("inworld-tts-2-flash", _inworld_tts_adapter),
    "minimax-tts-speech-2.8-hd": TtsModelSpec("minimax-tts-speech-2.8-hd", _minimax_tts_adapter),
    "minimax-tts-speech-2.8-turbo": TtsModelSpec(
        "minimax-tts-speech-2.8-turbo", _minimax_tts_adapter
    ),
    "minimax-tts-speech-2.6-hd": TtsModelSpec("minimax-tts-speech-2.6-hd", _minimax_tts_adapter),
    "minimax-tts-speech-2.6-turbo": TtsModelSpec(
        "minimax-tts-speech-2.6-turbo", _minimax_tts_adapter
    ),
    "Chatterbox-tts": TtsModelSpec("Chatterbox-tts", _chatterbox_tts_adapter),
}


def build_tts_payload(params: TextToSpeechParams) -> tuple[ModelId, dict[str, Any]]:
    """Build (model_id, payload) for a GMI Cloud Audio/TTS request."""
    model_id = resolve_model_id(params.model, params.custom_model_id)
    extra = parse_extra_params_json(params.extra_params_json)

    spec = TTS_MODEL_REGISTRY.get(str(model_id))
    adapter = spec.adapter if spec is not None else _passthrough_tts_adapter
    payload = adapter(model_id, params)
    payload.update(extra)
    return model_id, payload
