"""ComfyUI V1 fallback node wrappers (NODE_CLASS_MAPPINGS) for GMI Cloud."""

from __future__ import annotations

import hashlib
import json
import uuid
from typing import Any

from comfyui_gmicloud.credentials import GMICredentials, resolve_credentials
from comfyui_gmicloud.media import (
    image_batch_to_png_bytes_list,
    image_tensor_to_png_bytes,
    save_video_bytes,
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
    values: dict[str, Any],
) -> str:
    """Return a unique token when seed == -1, or a deterministic hash for fixed inputs."""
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
            hasher.update(json.dumps([key, val], sort_keys=True).encode("utf-8"))
        else:
            hasher.update(key.encode("utf-8"))
            hasher.update(str(type(val).__name__).encode("utf-8"))
            if hasattr(val, "shape"):
                hasher.update(str(val.shape).encode("utf-8"))
    return hasher.hexdigest()


class GMICloudCredentialsNode:
    """Resolve and validate GMI Cloud credentials without embedding secrets in workflows."""

    CATEGORY = "GMI Cloud/Auth"
    RETURN_TYPES = ("GMI_CREDENTIALS",)
    RETURN_NAMES = ("credentials",)
    FUNCTION = "execute"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, dict[str, Any]]:
        return {
            "required": {
                "env_var_name": (
                    "STRING",
                    {
                        "default": "GMI_API_KEY",
                        "multiline": False,
                        "tooltip": "Environment variable holding your GMI Cloud API key.",
                    },
                ),
            },
            "optional": {
                "api_key": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "tooltip": (
                            "Optional API key override. Leave empty and use GMI_API_KEY env var "
                            "to avoid saving secrets in exported workflow JSONs."
                        ),
                    },
                ),
                "org_id": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "tooltip": "Optional X-Organization-ID override (defaults to GMI_ORG_ID).",
                    },
                ),
                "timeout_seconds": (
                    "FLOAT",
                    {"default": 60.0, "min": 5.0, "max": 600.0, "step": 1.0},
                ),
            },
        }

    def execute(
        self,
        env_var_name: str,
        api_key: str = "",
        org_id: str = "",
        timeout_seconds: float = 60.0,
    ) -> tuple[GMICredentials]:
        creds = resolve_credentials(
            api_key=api_key,
            org_id=org_id,
            env_var_name=env_var_name,
            timeout_seconds=timeout_seconds,
        )
        return (creds,)


class GMICloudTextToImageNode:
    """Generate images via GMI Cloud Request Queue (Seedream, GPT-Image 2, Gemini Image)."""

    CATEGORY = "GMI Cloud/Image"
    RETURN_TYPES = ("IMAGE", "STRING", "STRING")
    RETURN_NAMES = ("images", "image_urls", "request_id")
    FUNCTION = "execute"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, dict[str, Any]]:
        return {
            "required": {
                "prompt": ("STRING", {"default": "", "multiline": True}),
                "model": (list(IMAGE_MODEL_CHOICES), {"default": IMAGE_MODEL_CHOICES[0]}),
                "aspect_or_size": (
                    list(ASPECT_OR_SIZE_CHOICES),
                    {"default": "1:1 (2048x2048)"},
                ),
            },
            "optional": {
                "credentials": ("GMI_CREDENTIALS",),
                "reference_image": ("IMAGE",),
                "num_images": ("INT", {"default": 1, "min": 1, "max": 4}),
                "quality": (list(IMAGE_QUALITY_CHOICES), {"default": "medium"}),
                "seed": ("INT", {"default": -1, "min": -1, "max": 2147483647}),
                "watermark": ("BOOLEAN", {"default": False}),
                "custom_model_id": ("STRING", {"default": "", "multiline": False}),
                "extra_params_json": ("STRING", {"default": "{}", "multiline": True}),
                "max_wait_seconds": ("INT", {"default": 180, "min": 10, "max": 1800}),
            },
        }

    @classmethod
    def IS_CHANGED(
        cls,
        prompt: str,
        model: str,
        aspect_or_size: str,
        credentials: GMICredentials | None = None,
        reference_image: Any = None,
        num_images: int = 1,
        quality: str = "medium",
        seed: int = -1,
        watermark: bool = False,
        custom_model_id: str = "",
        extra_params_json: str = "{}",
        max_wait_seconds: int = 180,
    ) -> str:
        return compute_node_fingerprint(
            seed=seed,
            credentials=credentials,
            values={
                "prompt": prompt,
                "model": model,
                "aspect_or_size": aspect_or_size,
                "reference_image": reference_image,
                "num_images": num_images,
                "quality": quality,
                "seed": seed,
                "watermark": watermark,
                "custom_model_id": custom_model_id,
                "extra_params_json": extra_params_json,
                "max_wait_seconds": max_wait_seconds,
            },
        )

    def execute(
        self,
        prompt: str,
        model: str,
        aspect_or_size: str,
        credentials: GMICredentials | None = None,
        reference_image: Any = None,
        num_images: int = 1,
        quality: str = "medium",
        seed: int = -1,
        watermark: bool = False,
        custom_model_id: str = "",
        extra_params_json: str = "{}",
        max_wait_seconds: int = 180,
    ) -> tuple[Any, str, str]:
        creds = resolve_credentials(credentials=credentials)
        ref_bytes = (
            image_batch_to_png_bytes_list(reference_image) if reference_image is not None else ()
        )
        result = generate_image(
            creds,
            ImageGenerationParams(
                prompt=prompt,
                model=model,
                aspect_or_size=aspect_or_size,
                num_images=num_images,
                quality=quality,
                seed=seed,
                watermark=watermark,
                custom_model_id=custom_model_id,
                extra_params_json=extra_params_json,
                max_wait_seconds=max_wait_seconds,
            ),
            reference_image_bytes=ref_bytes,
            check_interrupted=comfy_interrupt_check,
        )
        return (
            to_comfy_image(result.images_np),
            "\n".join(str(u) for u in result.image_urls),
            str(result.request_id),
        )


class GMICloudTextToVideoNode:
    """Generate videos from text via GMI Cloud Request Queue (Veo 3.1, Kling, Wan)."""

    CATEGORY = "GMI Cloud/Video"
    RETURN_TYPES = ("STRING", "STRING", "STRING")
    RETURN_NAMES = ("video", "video_url", "request_id")
    FUNCTION = "execute"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, dict[str, Any]]:
        return {
            "required": {
                "prompt": ("STRING", {"default": "", "multiline": True}),
                "model": (
                    list(TEXT_TO_VIDEO_MODEL_CHOICES),
                    {"default": TEXT_TO_VIDEO_MODEL_CHOICES[0]},
                ),
                "aspect_ratio": (list(T2V_ASPECT_RATIO_CHOICES), {"default": "16:9"}),
                "resolution": (list(VIDEO_RESOLUTION_CHOICES), {"default": "720p"}),
                "duration_seconds": ("INT", {"default": 6, "min": 2, "max": 30}),
            },
            "optional": {
                "credentials": ("GMI_CREDENTIALS",),
                "negative_prompt": ("STRING", {"default": "", "multiline": True}),
                "generate_audio": ("BOOLEAN", {"default": True}),
                "seed": ("INT", {"default": -1, "min": -1, "max": 2147483647}),
                "custom_model_id": ("STRING", {"default": "", "multiline": False}),
                "extra_params_json": ("STRING", {"default": "{}", "multiline": True}),
                "poll_interval_seconds": (
                    "FLOAT",
                    {"default": 3.0, "min": 0.5, "max": 30.0, "step": 0.5},
                ),
                "max_wait_seconds": ("INT", {"default": 600, "min": 15, "max": 3600}),
            },
        }

    @classmethod
    def IS_CHANGED(
        cls,
        prompt: str,
        model: str,
        aspect_ratio: str,
        resolution: str,
        duration_seconds: int,
        credentials: GMICredentials | None = None,
        negative_prompt: str = "",
        generate_audio: bool = True,
        seed: int = -1,
        custom_model_id: str = "",
        extra_params_json: str = "{}",
        poll_interval_seconds: float = 3.0,
        max_wait_seconds: int = 600,
    ) -> str:
        return compute_node_fingerprint(
            seed=seed,
            credentials=credentials,
            values={
                "prompt": prompt,
                "model": model,
                "aspect_ratio": aspect_ratio,
                "resolution": resolution,
                "duration_seconds": duration_seconds,
                "negative_prompt": negative_prompt,
                "generate_audio": generate_audio,
                "seed": seed,
                "custom_model_id": custom_model_id,
                "extra_params_json": extra_params_json,
                "poll_interval_seconds": poll_interval_seconds,
                "max_wait_seconds": max_wait_seconds,
            },
        )

    def execute(
        self,
        prompt: str,
        model: str,
        aspect_ratio: str,
        resolution: str,
        duration_seconds: int,
        credentials: GMICredentials | None = None,
        negative_prompt: str = "",
        generate_audio: bool = True,
        seed: int = -1,
        custom_model_id: str = "",
        extra_params_json: str = "{}",
        poll_interval_seconds: float = 3.0,
        max_wait_seconds: int = 600,
    ) -> tuple[str, str, str]:
        creds = resolve_credentials(credentials=credentials)
        result = generate_text_to_video(
            creds,
            TextToVideoParams(
                prompt=prompt,
                model=model,
                aspect_ratio=aspect_ratio,
                resolution=resolution,
                duration_seconds=duration_seconds,
                negative_prompt=negative_prompt,
                generate_audio=generate_audio,
                seed=seed,
                custom_model_id=custom_model_id,
                extra_params_json=extra_params_json,
                poll_interval_seconds=poll_interval_seconds,
                max_wait_seconds=max_wait_seconds,
            ),
            check_interrupted=comfy_interrupt_check,
        )
        saved_path = save_video_bytes(result.video_bytes, request_id=str(result.request_id))
        return (str(saved_path), str(result.video_url), str(result.request_id))


class GMICloudImageToVideoNode:
    """Animate ComfyUI IMAGE tensors via GMI Cloud's 2-step Upload API + Video Request Queue."""

    CATEGORY = "GMI Cloud/Video"
    RETURN_TYPES = ("STRING", "STRING", "STRING")
    RETURN_NAMES = ("video", "video_url", "request_id")
    FUNCTION = "execute"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, dict[str, Any]]:
        return {
            "required": {
                "first_frame": ("IMAGE",),
                "prompt": ("STRING", {"default": "", "multiline": True}),
                "model": (
                    list(IMAGE_TO_VIDEO_MODEL_CHOICES),
                    {"default": IMAGE_TO_VIDEO_MODEL_CHOICES[0]},
                ),
                "aspect_ratio": (list(I2V_ASPECT_RATIO_CHOICES), {"default": "adaptive"}),
                "resolution": (list(VIDEO_RESOLUTION_CHOICES), {"default": "720p"}),
                "duration_seconds": ("INT", {"default": 6, "min": 2, "max": 30}),
            },
            "optional": {
                "credentials": ("GMI_CREDENTIALS",),
                "last_frame": ("IMAGE",),
                "negative_prompt": ("STRING", {"default": "", "multiline": True}),
                "generate_audio": ("BOOLEAN", {"default": True}),
                "seed": ("INT", {"default": -1, "min": -1, "max": 2147483647}),
                "custom_model_id": ("STRING", {"default": "", "multiline": False}),
                "extra_params_json": ("STRING", {"default": "{}", "multiline": True}),
                "poll_interval_seconds": (
                    "FLOAT",
                    {"default": 3.0, "min": 0.5, "max": 30.0, "step": 0.5},
                ),
                "max_wait_seconds": ("INT", {"default": 600, "min": 15, "max": 3600}),
            },
        }

    @classmethod
    def IS_CHANGED(
        cls,
        first_frame: Any,
        prompt: str,
        model: str,
        aspect_ratio: str,
        resolution: str,
        duration_seconds: int,
        credentials: GMICredentials | None = None,
        last_frame: Any = None,
        negative_prompt: str = "",
        generate_audio: bool = True,
        seed: int = -1,
        custom_model_id: str = "",
        extra_params_json: str = "{}",
        poll_interval_seconds: float = 3.0,
        max_wait_seconds: int = 600,
    ) -> str:
        return compute_node_fingerprint(
            seed=seed,
            credentials=credentials,
            values={
                "first_frame": first_frame,
                "prompt": prompt,
                "model": model,
                "aspect_ratio": aspect_ratio,
                "resolution": resolution,
                "duration_seconds": duration_seconds,
                "last_frame": last_frame,
                "negative_prompt": negative_prompt,
                "generate_audio": generate_audio,
                "seed": seed,
                "custom_model_id": custom_model_id,
                "extra_params_json": extra_params_json,
                "poll_interval_seconds": poll_interval_seconds,
                "max_wait_seconds": max_wait_seconds,
            },
        )

    def execute(
        self,
        first_frame: Any,
        prompt: str,
        model: str,
        aspect_ratio: str,
        resolution: str,
        duration_seconds: int,
        credentials: GMICredentials | None = None,
        last_frame: Any = None,
        negative_prompt: str = "",
        generate_audio: bool = True,
        seed: int = -1,
        custom_model_id: str = "",
        extra_params_json: str = "{}",
        poll_interval_seconds: float = 3.0,
        max_wait_seconds: int = 600,
    ) -> tuple[str, str, str]:
        creds = resolve_credentials(credentials=credentials)
        first_bytes = image_tensor_to_png_bytes(first_frame)
        last_bytes = image_tensor_to_png_bytes(last_frame) if last_frame is not None else None
        result = generate_image_to_video(
            creds,
            ImageToVideoParams(
                prompt=prompt,
                model=model,
                aspect_ratio=aspect_ratio,
                resolution=resolution,
                duration_seconds=duration_seconds,
                negative_prompt=negative_prompt,
                generate_audio=generate_audio,
                seed=seed,
                custom_model_id=custom_model_id,
                extra_params_json=extra_params_json,
                poll_interval_seconds=poll_interval_seconds,
                max_wait_seconds=max_wait_seconds,
            ),
            first_frame_bytes=first_bytes,
            last_frame_bytes=last_bytes,
            check_interrupted=comfy_interrupt_check,
        )
        saved_path = save_video_bytes(result.video_bytes, request_id=str(result.request_id))
        return (str(saved_path), str(result.video_url), str(result.request_id))


class GMICloudTextToSpeechNode:
    """Synthesize speech via GMI Cloud TTS models (Inworld TTS 2, MiniMax Speech, Chatterbox)."""

    CATEGORY = "GMI Cloud/Audio"
    RETURN_TYPES = ("AUDIO", "STRING", "STRING")
    RETURN_NAMES = ("audio", "audio_url", "request_id")
    FUNCTION = "execute"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, dict[str, Any]]:
        return {
            "required": {
                "text": ("STRING", {"default": "", "multiline": True}),
                "model": (list(TTS_MODEL_CHOICES), {"default": TTS_MODEL_CHOICES[0]}),
                "voice_id": (
                    "STRING",
                    {
                        "default": "Dennis",
                        "multiline": False,
                        "tooltip": (
                            "Inworld voices (Dennis, Ashley, Olivia, Alex, Sarah, Hana, Clive), "
                            "MiniMax voices (English_expressive_narrator), "
                            "or Chatterbox voice_uuid."
                        ),
                    },
                ),
            },
            "optional": {
                "credentials": ("GMI_CREDENTIALS",),
                "speaking_rate": (
                    "FLOAT",
                    {"default": 1.0, "min": 0.5, "max": 2.0, "step": 0.05},
                ),
                "emotion": (list(TTS_EMOTION_CHOICES), {"default": "auto"}),
                "audio_format": (list(TTS_AUDIO_FORMAT_CHOICES), {"default": "wav"}),
                "sample_rate": ("INT", {"default": 48000, "min": 8000, "max": 48000}),
                "custom_model_id": ("STRING", {"default": "", "multiline": False}),
                "extra_params_json": ("STRING", {"default": "{}", "multiline": True}),
                "max_wait_seconds": ("INT", {"default": 120, "min": 10, "max": 600}),
            },
        }

    @classmethod
    def IS_CHANGED(
        cls,
        text: str,
        model: str,
        voice_id: str,
        credentials: GMICredentials | None = None,
        speaking_rate: float = 1.0,
        emotion: str = "auto",
        audio_format: str = "wav",
        sample_rate: int = 48000,
        custom_model_id: str = "",
        extra_params_json: str = "{}",
        max_wait_seconds: int = 120,
    ) -> str:
        return compute_node_fingerprint(
            credentials=credentials,
            values={
                "text": text,
                "model": model,
                "voice_id": voice_id,
                "speaking_rate": speaking_rate,
                "emotion": emotion,
                "audio_format": audio_format,
                "sample_rate": sample_rate,
                "custom_model_id": custom_model_id,
                "extra_params_json": extra_params_json,
                "max_wait_seconds": max_wait_seconds,
            },
        )

    def execute(
        self,
        text: str,
        model: str,
        voice_id: str,
        credentials: GMICredentials | None = None,
        speaking_rate: float = 1.0,
        emotion: str = "auto",
        audio_format: str = "wav",
        sample_rate: int = 48000,
        custom_model_id: str = "",
        extra_params_json: str = "{}",
        max_wait_seconds: int = 120,
    ) -> tuple[dict[str, Any], str, str]:
        creds = resolve_credentials(credentials=credentials)
        result = generate_speech(
            creds,
            TextToSpeechParams(
                text=text,
                model=model,
                voice_id=voice_id,
                speaking_rate=speaking_rate,
                emotion=emotion,
                audio_format=audio_format,
                sample_rate=sample_rate,
                custom_model_id=custom_model_id,
                extra_params_json=extra_params_json,
                max_wait_seconds=max_wait_seconds,
            ),
            check_interrupted=comfy_interrupt_check,
        )
        return (
            to_comfy_audio(result.waveform_np, result.sample_rate),
            str(result.audio_url),
            str(result.request_id),
        )


class GMICloudLLMPromptEnhancerNode:
    """Expand or rewrite prompts using GMI Cloud LLM Inference or GMI Router (/autoroute)."""

    CATEGORY = "GMI Cloud/LLM"
    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("enhanced_prompt", "selected_model")
    FUNCTION = "execute"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, dict[str, Any]]:
        return {
            "required": {
                "prompt": ("STRING", {"default": "", "multiline": True}),
                "preset": (list(PROMPT_PRESET_CHOICES), {"default": PROMPT_PRESET_CHOICES[0]}),
                "routing_mode": (
                    list(ROUTING_MODE_CHOICES),
                    {"default": ROUTING_MODE_CHOICES[0]},
                ),
            },
            "optional": {
                "credentials": ("GMI_CREDENTIALS",),
                "model": ("STRING", {"default": DEFAULT_LLM_MODEL, "multiline": False}),
                "system_prompt": ("STRING", {"default": "", "multiline": True}),
                "temperature": ("FLOAT", {"default": 0.7, "min": 0.0, "max": 2.0, "step": 0.05}),
                "max_tokens": ("INT", {"default": 512, "min": 32, "max": 4096}),
            },
        }

    @classmethod
    def IS_CHANGED(
        cls,
        prompt: str,
        preset: str,
        routing_mode: str,
        credentials: GMICredentials | None = None,
        model: str = DEFAULT_LLM_MODEL,
        system_prompt: str = "",
        temperature: float = 0.7,
        max_tokens: int = 512,
    ) -> str:
        return compute_node_fingerprint(
            credentials=credentials,
            values={
                "prompt": prompt,
                "preset": preset,
                "routing_mode": routing_mode,
                "model": model,
                "system_prompt": system_prompt,
                "temperature": temperature,
                "max_tokens": max_tokens,
            },
        )

    def execute(
        self,
        prompt: str,
        preset: str,
        routing_mode: str,
        credentials: GMICredentials | None = None,
        model: str = DEFAULT_LLM_MODEL,
        system_prompt: str = "",
        temperature: float = 0.7,
        max_tokens: int = 512,
    ) -> tuple[str, str]:
        creds = resolve_credentials(credentials=credentials)
        target = build_prompt_enhancer_target(routing_mode, model)
        result = enhance_prompt(
            creds,
            PromptEnhancerParams(
                prompt=prompt,
                target=target,
                preset=preset,
                system_prompt=system_prompt,
                temperature=temperature,
                max_tokens=max_tokens,
            ),
        )
        return (result.enhanced_prompt, str(result.selected_model))


NODE_CLASS_MAPPINGS: dict[str, type[Any]] = {
    "GMICloudCredentials": GMICloudCredentialsNode,
    "GMICloudTextToImage": GMICloudTextToImageNode,
    "GMICloudTextToVideo": GMICloudTextToVideoNode,
    "GMICloudImageToVideo": GMICloudImageToVideoNode,
    "GMICloudTextToSpeech": GMICloudTextToSpeechNode,
    "GMICloudLLMPromptEnhancer": GMICloudLLMPromptEnhancerNode,
}

NODE_DISPLAY_NAME_MAPPINGS: dict[str, str] = {
    "GMICloudCredentials": "GMI Cloud Credentials",
    "GMICloudTextToImage": "GMI Cloud Text to Image",
    "GMICloudTextToVideo": "GMI Cloud Text to Video",
    "GMICloudImageToVideo": "GMI Cloud Image to Video",
    "GMICloudTextToSpeech": "GMI Cloud Text to Speech",
    "GMICloudLLMPromptEnhancer": "GMI Cloud LLM Prompt Enhancer",
}
