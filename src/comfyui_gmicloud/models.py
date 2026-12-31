"""Declarative ModelSpec registry and pure payload builders for GMI Cloud model families."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal

from comfyui_gmicloud.client import RouterMode
from comfyui_gmicloud.credentials import ModelId, PublicMediaUrl
from comfyui_gmicloud.errors import GMIValidationError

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

_WXH_RE = re.compile(r"^([1-9]\d*)x([1-9]\d*)$")
_ASPECT_RE = re.compile(r"^([1-9]\d*):([1-9]\d*)$")
_SEEDREAM5_MIN_PIXELS = 3_686_400
_SEEDREAM5_MAX_PIXELS = 10_404_496
_KLING_V3_MODE_MAP: Mapping[str, str] = {"720p": "std", "1080p": "pro", "4k": "4k"}
_WAN3_RESOLUTION_MAP: Mapping[str, str] = {"480p": "480P", "720p": "720P", "1080p": "1080P"}
_WAN26_SIZE_MAP: Mapping[tuple[str, str], str] = {
    ("16:9", "1080p"): "1920*1080",
    ("16:9", "720p"): "1280*720",
    ("9:16", "1080p"): "1080*1920",
    ("9:16", "720p"): "720*1280",
    ("1:1", "1080p"): "1440*1440",
    ("1:1", "720p"): "960*960",
    ("4:3", "1080p"): "1632*1248",
    ("4:3", "720p"): "1088*832",
    ("3:4", "1080p"): "1248*1632",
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


def _require_positive_finite(value: int | float, *, field_name: str) -> None:
    if isinstance(value, bool) or not math.isfinite(float(value)) or value <= 0:
        raise GMIValidationError(f"{field_name} must be a finite positive number.")


def _parse_aspect_or_size(aspect_or_size: str) -> tuple[str | None, str | None]:
    mapped = _ASPECT_SIZE_TABLE.get(aspect_or_size)
    if mapped is not None:
        return mapped
    cleaned = aspect_or_size.strip()
    if not cleaned:
        raise GMIValidationError("aspect_or_size must not be empty.")
    if _WXH_RE.fullmatch(cleaned) or cleaned in ("2K", "3K"):
        return (cleaned, None)
    if _ASPECT_RE.fullmatch(cleaned):
        return (None, cleaned)
    raise GMIValidationError(
        f"Unsupported aspect_or_size {aspect_or_size!r}. Use a preset choice, "
        "'WxH' (e.g. '2048x2048'), '2K'/'3K', or 'W:H' (e.g. '16:9')."
    )


def _require_size(aspect_or_size: str, *, model_id: ModelId) -> str:
    size, _ = _parse_aspect_or_size(aspect_or_size)
    if size is None:
        raise GMIValidationError(
            f"{model_id} requires an explicit pixel size (e.g. '1:1 (2048x2048)'), "
            f"not bare aspect ratio {aspect_or_size!r}."
        )
    return size


def _require_aspect_ratio(aspect_or_size: str, *, model_id: ModelId) -> str:
    _, aspect_ratio = _parse_aspect_or_size(aspect_or_size)
    if aspect_ratio is None:
        raise GMIValidationError(
            f"{model_id} requires an aspect ratio (e.g. '4:5' or a preset choice), "
            f"not bare size {aspect_or_size!r}."
        )
    return aspect_ratio


@dataclass(frozen=True, slots=True)
class ImageGenerationParams:
    prompt: str
    model: str = "gemini-2.5-flash-image"
    aspect_or_size: str = "1:1 (2048x2048)"
    num_images: int = 1
    quality: str = "medium"
    seed: int = -1
    watermark: bool = False
    custom_model_id: str = ""
    extra_params_json: str = "{}"
    max_wait_seconds: int = 180


@dataclass(frozen=True, slots=True)
class VideoGenerationParams:
    """Unified parameter object for both Text-to-Video and Image-to-Video generation."""

    prompt: str = ""
    model: str = "veo-3.1-lite-generate-001"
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
class TextToVideoParams(VideoGenerationParams):
    aspect_ratio: str = "16:9"


@dataclass(frozen=True, slots=True)
class ImageToVideoParams(VideoGenerationParams):
    aspect_ratio: str = "adaptive"


@dataclass(frozen=True, slots=True)
class TextToSpeechParams:
    text: str
    model: str = "inworld-tts-2"
    voice_id: str = ""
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


@dataclass(frozen=True, slots=True)
class PreparedRequest:
    """Validated request skeleton built once before uploading local media artifacts."""

    model_id: ModelId
    base_payload: dict[str, Any]
    extra_params: dict[str, Any]
    first_frame_key: str = "image"
    last_frame_key: str | None = None


def build_prompt_enhancer_target(routing_mode: str, model: str) -> PromptEnhancerTarget:
    """Parse widget routing_mode + model into a validated discriminated union target."""
    if routing_mode == "direct_model":
        return DirectLlmTarget(
            kind="direct",
            model=ModelId(_require_non_empty_text(model, field_name="model")),
        )
    router_modes: Mapping[str, RouterMode] = {
        "gmi_router_balanced": "balanced",
        "gmi_router_quality": "quality",
        "gmi_router_cost": "cost",
    }
    mode = router_modes.get(routing_mode)
    if mode is not None:
        return RouterTarget(kind="router", mode=mode)
    raise GMIValidationError(f"Unsupported routing_mode: {routing_mode!r}")


def resolve_system_prompt(preset: str, custom_system_prompt: str = "") -> str:
    """Resolve the system prompt for a preset or custom_system_prompt."""
    if preset == "custom_system_prompt":
        return _require_non_empty_text(custom_system_prompt, field_name="system_prompt")
    resolved = PROMPT_PRESET_SYSTEM_PROMPTS.get(preset)
    if resolved is None:
        raise GMIValidationError(f"Unsupported prompt enhancer preset: {preset!r}")
    return resolved


# --- Image payload adapters ---


@dataclass(frozen=True, slots=True)
class ImageModelSpec:
    adapter: ImageAdapter
    max_ref_images: int | None = None
    max_total_images: int | None = None
    min_pixel_area: int | None = None
    max_pixel_area: int | None = None
    include_seed: bool = False
    include_output_format: bool = True


ImageAdapter = Callable[[ImageModelSpec, ModelId, ImageGenerationParams, int], dict[str, Any]]


def _validate_pixel_area(spec: ImageModelSpec, model_id: ModelId, size: str) -> None:
    if spec.min_pixel_area is None and spec.max_pixel_area is None:
        return
    match = _WXH_RE.fullmatch(size)
    if match is None:
        return
    area = int(match.group(1)) * int(match.group(2))
    if spec.min_pixel_area is not None and area < spec.min_pixel_area:
        raise GMIValidationError(
            f"{model_id} requires at least {spec.min_pixel_area:,} pixels (WxH), "
            f"got {size} ({area:,} pixels). Choose '1:1 (2048x2048)', '16:9 (2560x1440)', "
            "'9:16 (1440x2560)', '2K', or '3K'."
        )
    if spec.max_pixel_area is not None and area > spec.max_pixel_area:
        raise GMIValidationError(
            f"{model_id} supports at most {spec.max_pixel_area:,} pixels (WxH), "
            f"got {size} ({area:,} pixels)."
        )


def _seedream_image_adapter(
    spec: ImageModelSpec, model_id: ModelId, params: ImageGenerationParams, num_refs: int
) -> dict[str, Any]:
    if spec.max_ref_images is not None and num_refs > spec.max_ref_images:
        raise GMIValidationError(
            f"{model_id} supports at most {spec.max_ref_images} reference images."
        )
    if spec.max_total_images is not None and num_refs + params.num_images > spec.max_total_images:
        raise GMIValidationError(
            f"{model_id} requires reference_images ({num_refs}) + num_images "
            f"({params.num_images}) <= {spec.max_total_images}."
        )
    size = _require_size(params.aspect_or_size, model_id=model_id)
    _validate_pixel_area(spec, model_id, size)
    payload: dict[str, Any] = {
        "prompt": _require_non_empty_text(params.prompt, field_name="prompt"),
        "size": size,
        "max_images": params.num_images,
        "watermark": params.watermark,
    }
    if spec.include_output_format:
        payload["output_format"] = "png"
    if spec.include_seed:
        payload["seed"] = params.seed
    if params.num_images > 1:
        payload["sequential_image_generation"] = "auto"
    return payload


def _gpt_image2_adapter(
    _spec: ImageModelSpec, model_id: ModelId, params: ImageGenerationParams, num_refs: int
) -> dict[str, Any]:
    if num_refs > 0:
        raise GMIValidationError(
            f"{model_id} is text-only and does not accept reference images. "
            "Use model='custom' with custom_model_id='gpt-image-2-edit' for image edits."
        )
    if params.quality not in IMAGE_QUALITY_CHOICES:
        raise GMIValidationError(
            f"{model_id} quality must be one of {IMAGE_QUALITY_CHOICES}, got {params.quality!r}."
        )
    size = _require_size(params.aspect_or_size, model_id=model_id)
    if size in ("2K", "3K"):
        raise GMIValidationError(
            f"{model_id} does not support {size!r}; select an explicit WxH size such as "
            "'1:1 (1024x1024)' or '3:2 (1536x1024)'."
        )
    return {
        "prompt": _require_non_empty_text(params.prompt, field_name="prompt"),
        "size": size,
        "quality": params.quality,
        "output_format": "png",
        "n": params.num_images,
    }


def _gemini_image_adapter(
    spec: ImageModelSpec, model_id: ModelId, params: ImageGenerationParams, num_refs: int
) -> dict[str, Any]:
    if spec.max_ref_images is not None and num_refs > spec.max_ref_images:
        raise GMIValidationError(
            f"{model_id} supports at most {spec.max_ref_images} reference images."
        )
    return {
        "prompt": _require_non_empty_text(params.prompt, field_name="prompt"),
        "aspect_ratio": _require_aspect_ratio(params.aspect_or_size, model_id=model_id),
    }


def _passthrough_image_adapter(
    _spec: ImageModelSpec, _model_id: ModelId, params: ImageGenerationParams, _num_refs: int
) -> dict[str, Any]:
    return {"prompt": _require_non_empty_text(params.prompt, field_name="prompt")}


_SEEDREAM5_SPEC = ImageModelSpec(
    adapter=_seedream_image_adapter,
    max_ref_images=14,
    max_total_images=15,
    min_pixel_area=_SEEDREAM5_MIN_PIXELS,
    max_pixel_area=_SEEDREAM5_MAX_PIXELS,
    include_output_format=True,
)
_SEEDREAM4_SPEC = ImageModelSpec(
    adapter=_seedream_image_adapter,
    max_ref_images=10,
    max_total_images=15,
    include_seed=True,
    include_output_format=False,
)
_GEMINI_IMAGE_SPEC = ImageModelSpec(adapter=_gemini_image_adapter, max_ref_images=3)
_PASSTHROUGH_IMAGE_SPEC = ImageModelSpec(adapter=_passthrough_image_adapter)

IMAGE_MODEL_REGISTRY: Mapping[str, ImageModelSpec] = {
    "gemini-2.5-flash-image": _GEMINI_IMAGE_SPEC,
    "gemini-3-pro-image": _GEMINI_IMAGE_SPEC,
    "gemini-3.1-flash-image": _GEMINI_IMAGE_SPEC,
    "seedream-5.0-lite": _SEEDREAM5_SPEC,
    "seedream-5.0-pro": _SEEDREAM5_SPEC,
    "seedream-4-0-250828": _SEEDREAM4_SPEC,
    "gpt-image-2-generate": ImageModelSpec(adapter=_gpt_image2_adapter, max_ref_images=0),
}
IMAGE_MODEL_CHOICES: tuple[str, ...] = (*IMAGE_MODEL_REGISTRY, "custom")


def prepare_image_request(
    params: ImageGenerationParams, *, num_reference_images: int = 0
) -> PreparedRequest:
    """Validate all image params and build the base payload once before any uploads."""
    if not 1 <= params.num_images <= 4:
        raise GMIValidationError("num_images must be between 1 and 4.")
    _require_positive_finite(params.max_wait_seconds, field_name="max_wait_seconds")
    model_id = resolve_model_id(params.model, params.custom_model_id)
    extra = parse_extra_params_json(params.extra_params_json)
    spec = IMAGE_MODEL_REGISTRY.get(str(model_id), _PASSTHROUGH_IMAGE_SPEC)
    base_payload = spec.adapter(spec, model_id, params, num_reference_images)
    return PreparedRequest(model_id=model_id, base_payload=base_payload, extra_params=extra)


def finalize_image_request(
    prepared: PreparedRequest, *, reference_image_urls: Sequence[PublicMediaUrl] = ()
) -> tuple[ModelId, dict[str, Any]]:
    """Attach uploaded reference URLs and merge extra_params_json onto a prepared image request."""
    payload = dict(prepared.base_payload)
    if reference_image_urls:
        payload["image"] = [str(u) for u in reference_image_urls]
    payload.update(prepared.extra_params)
    return prepared.model_id, payload


def build_image_payload(
    params: ImageGenerationParams, *, reference_image_urls: Sequence[PublicMediaUrl] = ()
) -> tuple[ModelId, dict[str, Any]]:
    """Build (model_id, payload) for a GMI Cloud Image Generation request."""
    prepared = prepare_image_request(params, num_reference_images=len(reference_image_urls))
    return finalize_image_request(prepared, reference_image_urls=reference_image_urls)


# --- Video payload adapters ---

VideoMode = Literal["t2v", "i2v"]


@dataclass(frozen=True, slots=True)
class VideoBuildInput:
    model_id: ModelId
    params: VideoGenerationParams
    mode: VideoMode
    has_first_frame: bool = False
    has_last_frame: bool = False


@dataclass(frozen=True, slots=True)
class VideoModelSpec:
    adapter: VideoAdapter
    supports_t2v: bool
    supports_i2v: bool
    allowed_resolutions: tuple[str, ...] = ()
    duration_choices: tuple[int, ...] | None = None
    duration_range: tuple[int, int] | None = None
    allowed_t2v_ratios: tuple[str, ...] = ()
    allowed_i2v_ratios: tuple[str, ...] = ()
    supports_last_frame: bool = True
    first_frame_key: str = "image"
    last_frame_key: str | None = "last_frame"


VideoAdapter = Callable[[VideoModelSpec, VideoBuildInput], dict[str, Any]]


def _validate_video_constraints(spec: VideoModelSpec, req: VideoBuildInput) -> None:
    p = req.params
    if spec.duration_choices is not None and p.duration_seconds not in spec.duration_choices:
        choices_str = ", ".join(str(d) for d in spec.duration_choices)
        raise GMIValidationError(
            f"{req.model_id} supports duration_seconds of {choices_str} (got {p.duration_seconds})."
        )
    if spec.duration_range is not None:
        lo, hi = spec.duration_range
        if not lo <= p.duration_seconds <= hi:
            raise GMIValidationError(
                f"{req.model_id} supports duration_seconds between {lo} and {hi} "
                f"(got {p.duration_seconds})."
            )
    if spec.allowed_resolutions and p.resolution not in spec.allowed_resolutions:
        allowed_str = ", ".join(spec.allowed_resolutions)
        raise GMIValidationError(
            f"{req.model_id} supports resolutions {allowed_str} (got {p.resolution!r})."
        )
    allowed_ratios = spec.allowed_t2v_ratios if req.mode == "t2v" else spec.allowed_i2v_ratios
    if allowed_ratios and p.aspect_ratio not in allowed_ratios:
        ratios_str = ", ".join(allowed_ratios)
        raise GMIValidationError(
            f"{req.model_id} supports aspect_ratio {ratios_str} for {req.mode} "
            f"(got {p.aspect_ratio!r})."
        )
    if req.mode == "i2v" and not req.has_first_frame:
        raise GMIValidationError(f"{req.model_id} requires a first_frame image.")
    if req.has_last_frame and not spec.supports_last_frame:
        raise GMIValidationError(
            f"{req.model_id} does not support last_frame; use kling-v3-image-to-video, "
            "veo-3.1-*, or wan3.0-video for start+end frame interpolation."
        )


def _veo31_video_adapter(spec: VideoModelSpec, req: VideoBuildInput) -> dict[str, Any]:
    _validate_video_constraints(spec, req)
    p = req.params
    payload: dict[str, Any] = {
        "prompt": _require_non_empty_text(p.prompt, field_name="prompt"),
        "durationSeconds": p.duration_seconds,
        "resolution": p.resolution,
        "generateAudio": p.generate_audio,
    }
    if p.aspect_ratio != "adaptive":
        payload["aspectRatio"] = p.aspect_ratio
    if p.negative_prompt.strip():
        payload["negativePrompt"] = p.negative_prompt.strip()
    if p.seed >= 0:
        payload["seed"] = p.seed
    return payload


def _kling_turbo_video_adapter(spec: VideoModelSpec, req: VideoBuildInput) -> dict[str, Any]:
    _validate_video_constraints(spec, req)
    p = req.params
    payload: dict[str, Any] = {"duration": str(p.duration_seconds), "resolution": p.resolution}
    if req.mode == "i2v":
        if p.prompt.strip():
            payload["prompt"] = p.prompt.strip()
    else:
        payload["prompt"] = _require_non_empty_text(p.prompt, field_name="prompt")
        payload["aspect_ratio"] = p.aspect_ratio
    return payload


def _kling_v3_video_adapter(spec: VideoModelSpec, req: VideoBuildInput) -> dict[str, Any]:
    _validate_video_constraints(spec, req)
    p = req.params
    payload: dict[str, Any] = {
        "prompt": _require_non_empty_text(p.prompt, field_name="prompt"),
        "duration": str(p.duration_seconds),
        "mode": _KLING_V3_MODE_MAP[p.resolution],
        "sound": "on" if p.generate_audio else "off",
    }
    if p.negative_prompt.strip():
        payload["negative_prompt"] = p.negative_prompt.strip()
    if req.mode == "t2v":
        payload["aspect_ratio"] = p.aspect_ratio
    return payload


def _wan3_video_adapter(spec: VideoModelSpec, req: VideoBuildInput) -> dict[str, Any]:
    _validate_video_constraints(spec, req)
    p = req.params
    payload: dict[str, Any] = {
        "prompt": _require_non_empty_text(p.prompt, field_name="prompt"),
        "resolution": _WAN3_RESOLUTION_MAP[p.resolution],
        "ratio": p.aspect_ratio,
        "duration": p.duration_seconds,
        "prompt_extend": True,
        "watermark": False,
    }
    if p.negative_prompt.strip():
        payload["negative_prompt"] = p.negative_prompt.strip()
    if p.seed >= 0:
        payload["seed"] = p.seed
    return payload


def _wan26_t2v_adapter(spec: VideoModelSpec, req: VideoBuildInput) -> dict[str, Any]:
    if req.has_first_frame or req.has_last_frame:
        raise GMIValidationError(f"{req.model_id} is text-to-video only.")
    _validate_video_constraints(spec, req)
    p = req.params
    size = _WAN26_SIZE_MAP.get((p.aspect_ratio, p.resolution))
    if size is None:
        raise GMIValidationError(
            f"{req.model_id} does not support aspect_ratio={p.aspect_ratio!r} "
            f"at resolution={p.resolution!r}."
        )
    payload: dict[str, Any] = {
        "prompt": _require_non_empty_text(p.prompt, field_name="prompt"),
        "size": size,
        "duration": p.duration_seconds,
        "audio": p.generate_audio,
        "prompt_extend": True,
        "watermark": False,
    }
    if p.negative_prompt.strip():
        payload["negative_prompt"] = p.negative_prompt.strip()
    if p.seed >= 0:
        payload["seed"] = p.seed
    return payload


def _passthrough_video_adapter(_spec: VideoModelSpec, req: VideoBuildInput) -> dict[str, Any]:
    if req.params.prompt.strip():
        return {"prompt": req.params.prompt.strip()}
    if not req.has_first_frame:
        raise GMIValidationError("prompt must not be empty for text-to-video generation.")
    return {}


_VEO31_FULL_SPEC = VideoModelSpec(
    adapter=_veo31_video_adapter,
    supports_t2v=True,
    supports_i2v=True,
    allowed_resolutions=("720p", "1080p", "4k"),
    duration_choices=(4, 6, 8),
    allowed_t2v_ratios=("16:9", "9:16"),
    allowed_i2v_ratios=("16:9", "9:16", "adaptive"),
    first_frame_key="image",
    last_frame_key="lastFrame",
)
_VEO31_LITE_SPEC = replace(_VEO31_FULL_SPEC, allowed_resolutions=("720p", "1080p"))
_WAN3_SPEC = VideoModelSpec(
    adapter=_wan3_video_adapter,
    supports_t2v=True,
    supports_i2v=True,
    allowed_resolutions=("480p", "720p", "1080p"),
    duration_range=(2, 30),
    allowed_t2v_ratios=("16:9", "9:16", "1:1", "4:3", "3:4", "adaptive"),
    allowed_i2v_ratios=("16:9", "9:16", "1:1", "4:3", "3:4", "adaptive"),
    first_frame_key="first_frame",
    last_frame_key="last_frame",
)
_PASSTHROUGH_VIDEO_SPEC = VideoModelSpec(
    adapter=_passthrough_video_adapter,
    supports_t2v=True,
    supports_i2v=True,
    first_frame_key="image",
    last_frame_key="last_frame",
)

_KLING_TURBO_T2V_SPEC = VideoModelSpec(
    adapter=_kling_turbo_video_adapter,
    supports_t2v=True,
    supports_i2v=False,
    allowed_resolutions=("720p", "1080p"),
    duration_range=(3, 15),
    allowed_t2v_ratios=("16:9", "9:16", "1:1"),
    supports_last_frame=False,
    first_frame_key="first_frame",
    last_frame_key=None,
)
_KLING_V3_T2V_SPEC = VideoModelSpec(
    adapter=_kling_v3_video_adapter,
    supports_t2v=True,
    supports_i2v=False,
    allowed_resolutions=("720p", "1080p", "4k"),
    duration_range=(3, 15),
    allowed_t2v_ratios=("16:9", "9:16", "1:1"),
    first_frame_key="image",
    last_frame_key="image_tail",
)

VIDEO_MODEL_REGISTRY: Mapping[str, VideoModelSpec] = {
    "veo-3.1-lite-generate-001": _VEO31_LITE_SPEC,
    "veo-3.1-fast-generate-001": _VEO31_FULL_SPEC,
    "veo-3.1-generate-001": _VEO31_FULL_SPEC,
    "kling-3.0-turbo-t2v": _KLING_TURBO_T2V_SPEC,
    "kling-3.0-turbo-i2v": replace(
        _KLING_TURBO_T2V_SPEC, supports_t2v=False, supports_i2v=True, allowed_t2v_ratios=()
    ),
    "kling-v3-text-to-video": _KLING_V3_T2V_SPEC,
    "kling-v3-image-to-video": replace(
        _KLING_V3_T2V_SPEC, supports_t2v=False, supports_i2v=True, allowed_t2v_ratios=()
    ),
    "wan3.0-video": _WAN3_SPEC,
    "wan3.0-video-prime": _WAN3_SPEC,
    "wan2.6-t2v": VideoModelSpec(
        adapter=_wan26_t2v_adapter,
        supports_t2v=True,
        supports_i2v=False,
        allowed_resolutions=("720p", "1080p"),
        duration_choices=(5, 10, 15),
        supports_last_frame=False,
        first_frame_key="image",
        last_frame_key=None,
    ),
}

TEXT_TO_VIDEO_MODEL_CHOICES: tuple[str, ...] = (
    *(k for k, spec in VIDEO_MODEL_REGISTRY.items() if spec.supports_t2v),
    "custom",
)
IMAGE_TO_VIDEO_MODEL_CHOICES: tuple[str, ...] = (
    *(k for k, spec in VIDEO_MODEL_REGISTRY.items() if spec.supports_i2v),
    "custom",
)


def prepare_video_request(
    params: VideoGenerationParams,
    *,
    mode: VideoMode,
    has_first_frame: bool = False,
    has_last_frame: bool = False,
) -> PreparedRequest:
    """Validate all video params + timing once before uploading any frame bytes."""
    _require_positive_finite(params.poll_interval_seconds, field_name="poll_interval_seconds")
    _require_positive_finite(params.max_wait_seconds, field_name="max_wait_seconds")
    model_id = resolve_model_id(params.model, params.custom_model_id)
    extra = parse_extra_params_json(params.extra_params_json)

    spec = VIDEO_MODEL_REGISTRY.get(str(model_id), _PASSTHROUGH_VIDEO_SPEC)
    if mode == "t2v" and not spec.supports_t2v:
        raise GMIValidationError(
            f"{model_id} is an image-to-video model; use GMICloudImageToVideo instead."
        )
    if mode == "i2v" and not spec.supports_i2v:
        raise GMIValidationError(
            f"{model_id} is a text-to-video model; use GMICloudTextToVideo instead."
        )

    req = VideoBuildInput(
        model_id=model_id,
        params=params,
        mode=mode,
        has_first_frame=has_first_frame,
        has_last_frame=has_last_frame,
    )
    return PreparedRequest(
        model_id=model_id,
        base_payload=spec.adapter(spec, req),
        extra_params=extra,
        first_frame_key=spec.first_frame_key,
        last_frame_key=spec.last_frame_key,
    )


def finalize_video_request(
    prepared: PreparedRequest,
    *,
    first_frame_url: PublicMediaUrl | None = None,
    last_frame_url: PublicMediaUrl | None = None,
) -> tuple[ModelId, dict[str, Any]]:
    """Attach uploaded frame URLs and merge extra_params_json onto a prepared video request."""
    payload = dict(prepared.base_payload)
    if first_frame_url is not None:
        payload[prepared.first_frame_key] = str(first_frame_url)
    if last_frame_url is not None and prepared.last_frame_key is not None:
        payload[prepared.last_frame_key] = str(last_frame_url)
    payload.update(prepared.extra_params)
    return prepared.model_id, payload


def build_text_to_video_payload(params: VideoGenerationParams) -> tuple[ModelId, dict[str, Any]]:
    """Build (model_id, payload) for a GMI Cloud Text-to-Video request."""
    return finalize_video_request(prepare_video_request(params, mode="t2v"))


def build_image_to_video_payload(
    params: VideoGenerationParams,
    *,
    first_frame_url: PublicMediaUrl,
    last_frame_url: PublicMediaUrl | None = None,
) -> tuple[ModelId, dict[str, Any]]:
    """Build (model_id, payload) for a GMI Cloud Image-to-Video request."""
    prepared = prepare_video_request(
        params, mode="i2v", has_first_frame=True, has_last_frame=last_frame_url is not None
    )
    return finalize_video_request(
        prepared, first_frame_url=first_frame_url, last_frame_url=last_frame_url
    )


# --- Audio / TTS payload adapters ---

TtsAdapter = Callable[[ModelId, TextToSpeechParams], dict[str, Any]]


def _validate_speaking_rate(rate: float) -> None:
    if not math.isfinite(rate) or not 0.5 <= rate <= 2.0:
        raise GMIValidationError("speaking_rate must be a finite number between 0.5 and 2.0.")


def _inworld_tts_adapter(_model_id: ModelId, params: TextToSpeechParams) -> dict[str, Any]:
    if params.audio_format not in TTS_AUDIO_FORMAT_CHOICES:
        raise GMIValidationError(
            f"audio_format must be one of {TTS_AUDIO_FORMAT_CHOICES}, got {params.audio_format!r}."
        )
    _validate_speaking_rate(params.speaking_rate)
    return {
        "text": _require_non_empty_text(params.text, field_name="text"),
        "voice_id": params.voice_id.strip() or "Dennis",
        "audio_encoding": params.audio_format.upper(),
        "sample_rate_hertz": params.sample_rate,
        "speaking_rate": params.speaking_rate,
    }


def _minimax_tts_adapter(model_id: ModelId, params: TextToSpeechParams) -> dict[str, Any]:
    if params.emotion not in TTS_EMOTION_CHOICES:
        raise GMIValidationError(
            f"emotion must be one of {TTS_EMOTION_CHOICES}, got {params.emotion!r}."
        )
    _validate_speaking_rate(params.speaking_rate)
    if params.audio_format not in ("mp3", "flac"):
        raise GMIValidationError(
            f"{model_id} supports audio_format 'mp3' or 'flac' (got {params.audio_format!r}). "
            "Use 'mp3'/'flac' with PyAV ('av') installed, or switch to inworld-tts-2 for 'wav'."
        )
    if params.sample_rate not in _MINIMAX_SUPPORTED_SAMPLE_RATES:
        supported = ", ".join(str(r) for r in sorted(_MINIMAX_SUPPORTED_SAMPLE_RATES))
        raise GMIValidationError(
            f"{model_id} supports sample_rate in [{supported}] (got {params.sample_rate})."
        )
    return {
        "text": _require_non_empty_text(params.text, field_name="text"),
        "voice_id": params.voice_id.strip() or "English_expressive_narrator",
        "speed": params.speaking_rate,
        "emotion": params.emotion,
        "format": params.audio_format,
        "audio_sample_rate": str(params.sample_rate),
        "channel": "2",
    }


def _chatterbox_tts_adapter(model_id: ModelId, params: TextToSpeechParams) -> dict[str, Any]:
    voice_uuid = _require_non_empty_text(params.voice_id, field_name="voice_id (voice_uuid)")
    if params.audio_format not in ("wav", "mp3"):
        raise GMIValidationError(
            f"{model_id} supports audio_format 'wav' or 'mp3' (got {params.audio_format!r})."
        )
    return {
        "data": _require_non_empty_text(params.text, field_name="text"),
        "voice_uuid": voice_uuid,
        "output_format": params.audio_format,
        "sample_rate": params.sample_rate,
    }


def _passthrough_tts_adapter(_model_id: ModelId, params: TextToSpeechParams) -> dict[str, Any]:
    return {"text": _require_non_empty_text(params.text, field_name="text")}


@dataclass(frozen=True, slots=True)
class TtsModelSpec:
    adapter: TtsAdapter


_INWORLD_TTS_SPEC = TtsModelSpec(_inworld_tts_adapter)
_MINIMAX_TTS_SPEC = TtsModelSpec(_minimax_tts_adapter)

TTS_MODEL_REGISTRY: Mapping[str, TtsModelSpec] = {
    "inworld-tts-2": _INWORLD_TTS_SPEC,
    "inworld-tts-2-flash": _INWORLD_TTS_SPEC,
    "minimax-tts-speech-2.8-hd": _MINIMAX_TTS_SPEC,
    "minimax-tts-speech-2.8-turbo": _MINIMAX_TTS_SPEC,
    "minimax-tts-speech-2.6-hd": _MINIMAX_TTS_SPEC,
    "minimax-tts-speech-2.6-turbo": _MINIMAX_TTS_SPEC,
    "Chatterbox-tts": TtsModelSpec(_chatterbox_tts_adapter),
}
TTS_MODEL_CHOICES: tuple[str, ...] = (*TTS_MODEL_REGISTRY, "custom")


def build_tts_payload(params: TextToSpeechParams) -> tuple[ModelId, dict[str, Any]]:
    """Build (model_id, payload) for a GMI Cloud Audio/TTS request."""
    _require_positive_finite(params.max_wait_seconds, field_name="max_wait_seconds")
    model_id = resolve_model_id(params.model, params.custom_model_id)
    extra = parse_extra_params_json(params.extra_params_json)
    spec = TTS_MODEL_REGISTRY.get(str(model_id))
    adapter = spec.adapter if spec is not None else _passthrough_tts_adapter
    payload = adapter(model_id, params)
    payload.update(extra)
    return model_id, payload
