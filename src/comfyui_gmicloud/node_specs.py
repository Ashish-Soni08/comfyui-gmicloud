"""Single declarative source of truth for all 6 GMI Cloud ComfyUI nodes (shared by V1 & V3)."""

from __future__ import annotations

import hashlib
import json
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from comfyui_gmicloud.credentials import GMICredentials, resolve_credentials
from comfyui_gmicloud.media import (
    _image_to_numpy,
    image_batch_to_png_bytes_list,
    image_tensor_to_png_bytes,
    to_comfy_audio,
    to_comfy_image,
)
from comfyui_gmicloud.models import (
    ASPECT_OR_SIZE_CHOICES,
    DEFAULT_LLM_MODEL,
    I2V_ASPECT_RATIO_CHOICES,
    IMAGE_MODEL_CHOICES,
    IMAGE_QUALITY_CHOICES,
    IMAGE_TO_VIDEO_MODEL_CHOICES,
    PROMPT_PRESET_CHOICES,
    ROUTING_MODE_CHOICES,
    T2V_ASPECT_RATIO_CHOICES,
    TEXT_TO_VIDEO_MODEL_CHOICES,
    TTS_AUDIO_FORMAT_CHOICES,
    TTS_EMOTION_CHOICES,
    TTS_MODEL_CHOICES,
    VIDEO_RESOLUTION_CHOICES,
    ImageGenerationParams,
    ImageToVideoParams,
    PromptEnhancerParams,
    TextToSpeechParams,
    TextToVideoParams,
    build_prompt_enhancer_target,
)
from comfyui_gmicloud.services import (
    enhance_prompt,
    generate_image,
    generate_image_to_video,
    generate_speech,
    generate_text_to_video,
)

FieldKind = Literal["STRING", "COMBO", "INT", "FLOAT", "BOOLEAN", "IMAGE", "CREDENTIALS"]
OutputKind = Literal["CREDENTIALS", "IMAGE", "VIDEO", "AUDIO", "STRING"]
VideoFormatter = Callable[[bytes, str], Any]
NodeRunner = Callable[[Mapping[str, Any], VideoFormatter], tuple[Any, ...]]

WIDGET_FIELD_KINDS: frozenset[FieldKind] = frozenset({"STRING", "COMBO", "INT", "FLOAT", "BOOLEAN"})


@dataclass(frozen=True, slots=True)
class FieldSpec:
    name: str
    kind: FieldKind
    required: bool = True
    default: Any = None
    options: tuple[str, ...] = ()
    min_val: int | float | None = None
    max_val: int | float | None = None
    step: int | float | None = None
    multiline: bool = False
    tooltip: str = ""
    control_after_generate: bool | None = None


@dataclass(frozen=True, slots=True)
class OutputSpec:
    name: str
    kind: OutputKind


@dataclass(frozen=True, slots=True)
class NodeSpec:
    node_id: str
    display_name: str
    category: str
    description: str
    inputs: tuple[FieldSpec, ...]
    outputs: tuple[OutputSpec, ...]
    runner: NodeRunner
    has_fingerprint: bool = True
    seed_field: str | None = None


def comfy_interrupt_check() -> None:
    """Propagate ComfyUI user cancellation if running inside ComfyUI."""
    try:
        import comfy.model_management as mm  # type: ignore[import-not-found]
    except ImportError:
        return
    mm.throw_exception_if_processing_interrupted()


def compute_node_fingerprint(
    *,
    seed: int | None = None,
    credentials: GMICredentials | None = None,
    values: Mapping[str, Any],
) -> str:
    """Return a unique token when seed < 0, or a deterministic pixel-aware hash for fixed inputs."""
    if seed is not None and seed < 0:
        return uuid.uuid4().hex
    hasher = hashlib.sha256()
    if credentials is not None:
        key_hash = hashlib.sha256(str(credentials.api_key).encode("utf-8")).hexdigest()
        hasher.update(key_hash.encode("utf-8"))
        hasher.update(str(credentials.org_id or "").encode("utf-8"))
        hasher.update(credentials.request_queue_base_url.encode("utf-8"))
        hasher.update(credentials.llm_base_url.encode("utf-8"))
        hasher.update(credentials.router_base_url.encode("utf-8"))
    for key in sorted(values):
        val = values[key]
        if isinstance(val, (str, int, float, bool)) or val is None:
            hasher.update(json.dumps([key, val], sort_keys=True, allow_nan=True).encode("utf-8"))
        elif isinstance(val, np.ndarray) or hasattr(val, "shape"):
            arr = np.ascontiguousarray(_image_to_numpy(val))
            hasher.update(key.encode("utf-8"))
            hasher.update(b"\x00tensor\x00")
            hasher.update(str(arr.dtype).encode("utf-8"))
            hasher.update(str(arr.shape).encode("utf-8"))
            hasher.update(memoryview(arr).cast("B"))
        else:
            hasher.update(key.encode("utf-8"))
            hasher.update(type(val).__name__.encode("utf-8"))
            hasher.update(repr(val).encode("utf-8"))
    return hasher.hexdigest()


def bind_node_inputs(
    spec: NodeSpec,
    args: tuple[Any, ...],
    kwargs: Mapping[str, Any],
    *,
    strict_required: bool,
) -> dict[str, Any]:
    """Bind positional and keyword inputs against a NodeSpec with defaults."""
    if len(args) > len(spec.inputs):
        raise TypeError(
            f"{spec.node_id} takes at most {len(spec.inputs)} positional arguments "
            f"({len(args)} given)."
        )
    bound: dict[str, Any] = {}
    for idx, val in enumerate(args):
        bound[spec.inputs[idx].name] = val
    for key, val in kwargs.items():
        if key in bound:
            raise TypeError(f"{spec.node_id} got multiple values for argument {key!r}.")
        bound[key] = val

    resolved: dict[str, Any] = {}
    for field in spec.inputs:
        if field.name in bound:
            resolved[field.name] = bound[field.name]
        elif not field.required or not strict_required:
            resolved[field.name] = field.default
        else:
            raise TypeError(f"{spec.node_id} missing required argument: {field.name!r}")
    return resolved


def fingerprint_from_kwargs(
    spec: NodeSpec,
    args: tuple[Any, ...],
    kwargs: Mapping[str, Any],
) -> str:
    """Compute a node fingerprint safely even when legacy ComfyUI omits linked inputs."""
    resolved = bind_node_inputs(spec, args, kwargs, strict_required=False)
    raw_creds = resolved.get("credentials")
    creds = raw_creds if isinstance(raw_creds, GMICredentials) else None
    raw_seed = resolved.get(spec.seed_field) if spec.seed_field is not None else None
    seed = raw_seed if isinstance(raw_seed, int) and not isinstance(raw_seed, bool) else None
    values = {k: v for k, v in resolved.items() if k != "credentials"}
    return compute_node_fingerprint(seed=seed, credentials=creds, values=values)


def execute_node_spec(
    spec: NodeSpec,
    args: tuple[Any, ...],
    kwargs: Mapping[str, Any],
    *,
    video_formatter: VideoFormatter,
) -> tuple[Any, ...]:
    """Bind inputs and invoke the shared runner for a NodeSpec."""
    resolved = bind_node_inputs(spec, args, kwargs, strict_required=True)
    return spec.runner(resolved, video_formatter)


# --- Shared node execution runners ---


def _run_credentials(
    inputs: Mapping[str, Any],
    _video_formatter: VideoFormatter,
) -> tuple[Any, ...]:
    creds = resolve_credentials(
        api_key=inputs["api_key"],
        org_id=inputs["org_id"],
        env_var_name=inputs["env_var_name"],
        timeout_seconds=inputs["timeout_seconds"],
    )
    return (creds,)


def _run_text_to_image(
    inputs: Mapping[str, Any],
    _video_formatter: VideoFormatter,
) -> tuple[Any, ...]:
    creds = resolve_credentials(credentials=inputs["credentials"])
    ref_img = inputs["reference_image"]
    ref_bytes = image_batch_to_png_bytes_list(ref_img) if ref_img is not None else ()
    result = generate_image(
        creds,
        ImageGenerationParams(
            prompt=inputs["prompt"],
            model=inputs["model"],
            aspect_or_size=inputs["aspect_or_size"],
            num_images=inputs["num_images"],
            quality=inputs["quality"],
            seed=inputs["seed"],
            watermark=inputs["watermark"],
            custom_model_id=inputs["custom_model_id"],
            extra_params_json=inputs["extra_params_json"],
            max_wait_seconds=inputs["max_wait_seconds"],
        ),
        reference_image_bytes=ref_bytes,
        check_interrupted=comfy_interrupt_check,
    )
    return (
        to_comfy_image(result.images_np),
        "\n".join(str(u) for u in result.image_urls),
        str(result.request_id),
    )


def _run_text_to_video(
    inputs: Mapping[str, Any],
    video_formatter: VideoFormatter,
) -> tuple[Any, ...]:
    creds = resolve_credentials(credentials=inputs["credentials"])
    result = generate_text_to_video(
        creds,
        TextToVideoParams(
            prompt=inputs["prompt"],
            model=inputs["model"],
            aspect_ratio=inputs["aspect_ratio"],
            resolution=inputs["resolution"],
            duration_seconds=inputs["duration_seconds"],
            negative_prompt=inputs["negative_prompt"],
            generate_audio=inputs["generate_audio"],
            seed=inputs["seed"],
            custom_model_id=inputs["custom_model_id"],
            extra_params_json=inputs["extra_params_json"],
            poll_interval_seconds=inputs["poll_interval_seconds"],
            max_wait_seconds=inputs["max_wait_seconds"],
        ),
        check_interrupted=comfy_interrupt_check,
    )
    formatted = video_formatter(result.video_bytes, str(result.request_id))
    return (formatted, str(result.video_url), str(result.request_id))


def _run_image_to_video(
    inputs: Mapping[str, Any],
    video_formatter: VideoFormatter,
) -> tuple[Any, ...]:
    creds = resolve_credentials(credentials=inputs["credentials"])
    first_bytes = image_tensor_to_png_bytes(inputs["first_frame"])
    last_frame = inputs["last_frame"]
    last_bytes = image_tensor_to_png_bytes(last_frame) if last_frame is not None else None
    result = generate_image_to_video(
        creds,
        ImageToVideoParams(
            prompt=inputs["prompt"],
            model=inputs["model"],
            aspect_ratio=inputs["aspect_ratio"],
            resolution=inputs["resolution"],
            duration_seconds=inputs["duration_seconds"],
            negative_prompt=inputs["negative_prompt"],
            generate_audio=inputs["generate_audio"],
            seed=inputs["seed"],
            custom_model_id=inputs["custom_model_id"],
            extra_params_json=inputs["extra_params_json"],
            poll_interval_seconds=inputs["poll_interval_seconds"],
            max_wait_seconds=inputs["max_wait_seconds"],
        ),
        first_frame_bytes=first_bytes,
        last_frame_bytes=last_bytes,
        check_interrupted=comfy_interrupt_check,
    )
    formatted = video_formatter(result.video_bytes, str(result.request_id))
    return (formatted, str(result.video_url), str(result.request_id))


def _run_text_to_speech(
    inputs: Mapping[str, Any],
    _video_formatter: VideoFormatter,
) -> tuple[Any, ...]:
    creds = resolve_credentials(credentials=inputs["credentials"])
    result = generate_speech(
        creds,
        TextToSpeechParams(
            text=inputs["text"],
            model=inputs["model"],
            voice_id=inputs["voice_id"],
            speaking_rate=inputs["speaking_rate"],
            emotion=inputs["emotion"],
            audio_format=inputs["audio_format"],
            sample_rate=inputs["sample_rate"],
            custom_model_id=inputs["custom_model_id"],
            extra_params_json=inputs["extra_params_json"],
            max_wait_seconds=inputs["max_wait_seconds"],
        ),
        check_interrupted=comfy_interrupt_check,
    )
    return (
        to_comfy_audio(result.waveform_np, result.sample_rate),
        str(result.audio_url),
        str(result.request_id),
    )


def _run_llm_prompt_enhancer(
    inputs: Mapping[str, Any],
    _video_formatter: VideoFormatter,
) -> tuple[Any, ...]:
    creds = resolve_credentials(credentials=inputs["credentials"])
    target = build_prompt_enhancer_target(inputs["routing_mode"], inputs["model"])
    result = enhance_prompt(
        creds,
        PromptEnhancerParams(
            prompt=inputs["prompt"],
            target=target,
            preset=inputs["preset"],
            system_prompt=inputs["system_prompt"],
            temperature=inputs["temperature"],
            max_tokens=inputs["max_tokens"],
        ),
    )
    return (result.enhanced_prompt, str(result.selected_model))


# --- Declarative node catalog ---

_VIDEO_OPTIONAL_FIELDS: tuple[FieldSpec, ...] = (
    FieldSpec("negative_prompt", "STRING", required=False, default="", multiline=True),
    FieldSpec("generate_audio", "BOOLEAN", required=False, default=True),
    FieldSpec(
        "seed",
        "INT",
        required=False,
        default=-1,
        min_val=-1,
        max_val=2147483647,
        control_after_generate=False,
    ),
    FieldSpec("custom_model_id", "STRING", required=False, default=""),
    FieldSpec("extra_params_json", "STRING", required=False, default="{}", multiline=True),
    FieldSpec(
        "poll_interval_seconds",
        "FLOAT",
        required=False,
        default=3.0,
        min_val=0.5,
        max_val=30.0,
        step=0.5,
    ),
    FieldSpec("max_wait_seconds", "INT", required=False, default=600, min_val=15, max_val=3600),
)

ALL_NODE_SPECS: tuple[NodeSpec, ...] = (
    NodeSpec(
        node_id="GMICloudCredentials",
        display_name="GMI Cloud Credentials",
        category="GMI Cloud/Auth",
        description=(
            "Resolve GMI Cloud API credentials from environment variables (recommended) "
            "or an explicit override."
        ),
        inputs=(
            FieldSpec(
                "env_var_name",
                "STRING",
                default="GMI_API_KEY",
                tooltip="Environment variable holding your GMI Cloud API key.",
            ),
            FieldSpec(
                "api_key",
                "STRING",
                required=False,
                default="",
                tooltip=(
                    "Optional API key override. Leave empty and use GMI_API_KEY env var "
                    "to avoid saving secrets in exported workflow JSONs."
                ),
            ),
            FieldSpec(
                "org_id",
                "STRING",
                required=False,
                default="",
                tooltip="Optional X-Organization-ID override (defaults to GMI_ORG_ID).",
            ),
            FieldSpec(
                "timeout_seconds",
                "FLOAT",
                required=False,
                default=60.0,
                min_val=5.0,
                max_val=600.0,
                step=1.0,
            ),
        ),
        outputs=(OutputSpec("credentials", "CREDENTIALS"),),
        runner=_run_credentials,
        has_fingerprint=False,
    ),
    NodeSpec(
        node_id="GMICloudTextToImage",
        display_name="GMI Cloud Text to Image",
        category="GMI Cloud/Image",
        description="Generate images on GMI Cloud Request Queue with optional reference image.",
        inputs=(
            FieldSpec("prompt", "STRING", default="", multiline=True),
            FieldSpec(
                "model",
                "COMBO",
                default=IMAGE_MODEL_CHOICES[0],
                options=IMAGE_MODEL_CHOICES,
            ),
            FieldSpec(
                "aspect_or_size",
                "COMBO",
                default="1:1 (2048x2048)",
                options=ASPECT_OR_SIZE_CHOICES,
            ),
            FieldSpec("credentials", "CREDENTIALS", required=False),
            FieldSpec("reference_image", "IMAGE", required=False),
            FieldSpec("num_images", "INT", required=False, default=1, min_val=1, max_val=4),
            FieldSpec(
                "quality",
                "COMBO",
                required=False,
                default="medium",
                options=IMAGE_QUALITY_CHOICES,
            ),
            FieldSpec(
                "seed",
                "INT",
                required=False,
                default=-1,
                min_val=-1,
                max_val=2147483647,
                control_after_generate=False,
            ),
            FieldSpec("watermark", "BOOLEAN", required=False, default=False),
            FieldSpec("custom_model_id", "STRING", required=False, default=""),
            FieldSpec("extra_params_json", "STRING", required=False, default="{}", multiline=True),
            FieldSpec(
                "max_wait_seconds", "INT", required=False, default=180, min_val=10, max_val=1800
            ),
        ),
        outputs=(
            OutputSpec("images", "IMAGE"),
            OutputSpec("image_urls", "STRING"),
            OutputSpec("request_id", "STRING"),
        ),
        runner=_run_text_to_image,
        seed_field="seed",
    ),
    NodeSpec(
        node_id="GMICloudTextToVideo",
        display_name="GMI Cloud Text to Video",
        category="GMI Cloud/Video",
        description=(
            "Generate video from a text prompt using Veo 3.1, Kling, or Wan on GMI Cloud."
        ),
        inputs=(
            FieldSpec("prompt", "STRING", default="", multiline=True),
            FieldSpec(
                "model",
                "COMBO",
                default=TEXT_TO_VIDEO_MODEL_CHOICES[0],
                options=TEXT_TO_VIDEO_MODEL_CHOICES,
            ),
            FieldSpec(
                "aspect_ratio",
                "COMBO",
                default="16:9",
                options=T2V_ASPECT_RATIO_CHOICES,
            ),
            FieldSpec(
                "resolution",
                "COMBO",
                default="720p",
                options=VIDEO_RESOLUTION_CHOICES,
            ),
            FieldSpec("duration_seconds", "INT", default=6, min_val=2, max_val=30),
            FieldSpec("credentials", "CREDENTIALS", required=False),
            *_VIDEO_OPTIONAL_FIELDS,
        ),
        outputs=(
            OutputSpec("video", "VIDEO"),
            OutputSpec("video_url", "STRING"),
            OutputSpec("request_id", "STRING"),
        ),
        runner=_run_text_to_video,
        seed_field="seed",
    ),
    NodeSpec(
        node_id="GMICloudImageToVideo",
        display_name="GMI Cloud Image to Video",
        category="GMI Cloud/Video",
        description=(
            "Automatically upload first_frame (and optional last_frame) to GMI Cloud and "
            "generate video with Veo 3.1, Kling, or Wan."
        ),
        inputs=(
            FieldSpec("first_frame", "IMAGE"),
            FieldSpec("prompt", "STRING", default="", multiline=True),
            FieldSpec(
                "model",
                "COMBO",
                default=IMAGE_TO_VIDEO_MODEL_CHOICES[0],
                options=IMAGE_TO_VIDEO_MODEL_CHOICES,
            ),
            FieldSpec(
                "aspect_ratio",
                "COMBO",
                default="adaptive",
                options=I2V_ASPECT_RATIO_CHOICES,
            ),
            FieldSpec(
                "resolution",
                "COMBO",
                default="720p",
                options=VIDEO_RESOLUTION_CHOICES,
            ),
            FieldSpec("duration_seconds", "INT", default=6, min_val=2, max_val=30),
            FieldSpec("credentials", "CREDENTIALS", required=False),
            FieldSpec("last_frame", "IMAGE", required=False),
            *_VIDEO_OPTIONAL_FIELDS,
        ),
        outputs=(
            OutputSpec("video", "VIDEO"),
            OutputSpec("video_url", "STRING"),
            OutputSpec("request_id", "STRING"),
        ),
        runner=_run_image_to_video,
        seed_field="seed",
    ),
    NodeSpec(
        node_id="GMICloudTextToSpeech",
        display_name="GMI Cloud Text to Speech",
        category="GMI Cloud/Audio",
        description="Synthesize speech audio using Inworld TTS 2, MiniMax Speech, or Chatterbox.",
        inputs=(
            FieldSpec("text", "STRING", default="", multiline=True),
            FieldSpec(
                "model",
                "COMBO",
                default=TTS_MODEL_CHOICES[0],
                options=TTS_MODEL_CHOICES,
            ),
            FieldSpec(
                "voice_id",
                "STRING",
                default="",
                tooltip=(
                    "Leave blank for each model family's default voice (Inworld: Dennis; "
                    "MiniMax: English_expressive_narrator). Required voice_uuid for Chatterbox-tts."
                ),
            ),
            FieldSpec("credentials", "CREDENTIALS", required=False),
            FieldSpec(
                "speaking_rate",
                "FLOAT",
                required=False,
                default=1.0,
                min_val=0.5,
                max_val=2.0,
                step=0.05,
            ),
            FieldSpec(
                "emotion",
                "COMBO",
                required=False,
                default="auto",
                options=TTS_EMOTION_CHOICES,
            ),
            FieldSpec(
                "audio_format",
                "COMBO",
                required=False,
                default="wav",
                options=TTS_AUDIO_FORMAT_CHOICES,
            ),
            FieldSpec(
                "sample_rate", "INT", required=False, default=48000, min_val=8000, max_val=48000
            ),
            FieldSpec("custom_model_id", "STRING", required=False, default=""),
            FieldSpec("extra_params_json", "STRING", required=False, default="{}", multiline=True),
            FieldSpec(
                "max_wait_seconds", "INT", required=False, default=120, min_val=10, max_val=600
            ),
        ),
        outputs=(
            OutputSpec("audio", "AUDIO"),
            OutputSpec("audio_url", "STRING"),
            OutputSpec("request_id", "STRING"),
        ),
        runner=_run_text_to_speech,
    ),
    NodeSpec(
        node_id="GMICloudLLMPromptEnhancer",
        display_name="GMI Cloud LLM Prompt Enhancer",
        category="GMI Cloud/LLM",
        description=(
            "Expand rough prompts using GMI Cloud's OpenAI-compatible LLM endpoint or "
            "GMI Router (/autoroute)."
        ),
        inputs=(
            FieldSpec("prompt", "STRING", default="", multiline=True),
            FieldSpec(
                "preset",
                "COMBO",
                default=PROMPT_PRESET_CHOICES[0],
                options=PROMPT_PRESET_CHOICES,
            ),
            FieldSpec(
                "routing_mode",
                "COMBO",
                default=ROUTING_MODE_CHOICES[0],
                options=ROUTING_MODE_CHOICES,
            ),
            FieldSpec("credentials", "CREDENTIALS", required=False),
            FieldSpec("model", "STRING", required=False, default=DEFAULT_LLM_MODEL),
            FieldSpec("system_prompt", "STRING", required=False, default="", multiline=True),
            FieldSpec(
                "temperature",
                "FLOAT",
                required=False,
                default=0.7,
                min_val=0.0,
                max_val=2.0,
                step=0.05,
                tooltip="Sampling temperature (applies to direct_model mode only).",
            ),
            FieldSpec(
                "max_tokens",
                "INT",
                required=False,
                default=512,
                min_val=32,
                max_val=4096,
                tooltip="Maximum output tokens (applies to direct_model mode only).",
            ),
        ),
        outputs=(
            OutputSpec("enhanced_prompt", "STRING"),
            OutputSpec("selected_model", "STRING"),
        ),
        runner=_run_llm_prompt_enhancer,
    ),
)

NODE_SPEC_BY_ID: Mapping[str, NodeSpec] = {spec.node_id: spec for spec in ALL_NODE_SPECS}
