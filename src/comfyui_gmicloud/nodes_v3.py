"""ComfyUI V3 node wrappers (comfy_api.latest) for GMI Cloud."""

from __future__ import annotations

from typing import Any

from comfy_api.latest import ComfyExtension, io  # type: ignore[import-not-found]

from comfyui_gmicloud.credentials import GMICredentials, resolve_credentials
from comfyui_gmicloud.media import (
    image_batch_to_png_bytes_list,
    image_tensor_to_png_bytes,
    to_comfy_audio,
    to_comfy_image,
    to_comfy_video_v3,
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
from comfyui_gmicloud.nodes_v1 import comfy_interrupt_check, compute_node_fingerprint
from comfyui_gmicloud.services import (
    enhance_prompt,
    generate_image,
    generate_image_to_video,
    generate_speech,
    generate_text_to_video,
)

CredentialsType = io.Custom("GMI_CREDENTIALS")


class GMICloudCredentials(io.ComfyNode):  # type: ignore[misc]
    """Resolve and validate GMI Cloud credentials without saving secrets in workflows."""

    @classmethod
    def define_schema(cls) -> Any:
        return io.Schema(
            node_id="GMICloudCredentials",
            display_name="GMI Cloud Credentials",
            category="GMI Cloud/Auth",
            description=(
                "Resolve GMI Cloud API credentials from environment variables (recommended) "
                "or an explicit override."
            ),
            inputs=[
                io.String.Input(
                    "env_var_name",
                    default="GMI_API_KEY",
                    tooltip="Environment variable holding your GMI Cloud API key.",
                ),
                io.String.Input(
                    "api_key",
                    default="",
                    optional=True,
                    tooltip=(
                        "Optional API key override. Leave empty and use GMI_API_KEY env var "
                        "to avoid saving secrets in shared workflows."
                    ),
                ),
                io.String.Input(
                    "org_id",
                    default="",
                    optional=True,
                    tooltip="Optional X-Organization-ID override (defaults to GMI_ORG_ID).",
                ),
                io.Float.Input(
                    "timeout_seconds",
                    default=60.0,
                    min=5.0,
                    max=600.0,
                    step=1.0,
                    optional=True,
                ),
            ],
            outputs=[CredentialsType.Output(display_name="credentials")],
        )

    @classmethod
    def execute(
        cls,
        env_var_name: str,
        api_key: str = "",
        org_id: str = "",
        timeout_seconds: float = 60.0,
    ) -> Any:
        creds = resolve_credentials(
            api_key=api_key,
            org_id=org_id,
            env_var_name=env_var_name,
            timeout_seconds=timeout_seconds,
        )
        return io.NodeOutput(creds)


class GMICloudTextToImage(io.ComfyNode):  # type: ignore[misc]
    """Generate images via GMI Cloud Request Queue (Seedream, GPT-Image 2, Gemini Image)."""

    @classmethod
    def define_schema(cls) -> Any:
        return io.Schema(
            node_id="GMICloudTextToImage",
            display_name="GMI Cloud Text to Image",
            category="GMI Cloud/Image",
            description="Generate images on GMI Cloud Request Queue with optional reference image.",
            inputs=[
                io.String.Input("prompt", default="", multiline=True),
                io.Combo.Input(
                    "model",
                    options=list(IMAGE_MODEL_CHOICES),
                    default=IMAGE_MODEL_CHOICES[0],
                ),
                io.Combo.Input(
                    "aspect_or_size",
                    options=list(ASPECT_OR_SIZE_CHOICES),
                    default="1:1 (2048x2048)",
                ),
                CredentialsType.Input("credentials", optional=True),
                io.Image.Input("reference_image", optional=True),
                io.Int.Input("num_images", default=1, min=1, max=4, optional=True),
                io.Combo.Input(
                    "quality",
                    options=list(IMAGE_QUALITY_CHOICES),
                    default="medium",
                    optional=True,
                ),
                io.Int.Input("seed", default=-1, min=-1, max=2147483647, optional=True),
                io.Boolean.Input("watermark", default=False, optional=True),
                io.String.Input("custom_model_id", default="", optional=True),
                io.String.Input(
                    "extra_params_json",
                    default="{}",
                    multiline=True,
                    optional=True,
                ),
                io.Int.Input("max_wait_seconds", default=180, min=10, max=1800, optional=True),
            ],
            outputs=[
                io.Image.Output(display_name="images"),
                io.String.Output(display_name="image_urls"),
                io.String.Output(display_name="request_id"),
            ],
        )

    @classmethod
    def fingerprint_inputs(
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

    @classmethod
    def execute(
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
    ) -> Any:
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
        return io.NodeOutput(
            to_comfy_image(result.images_np),
            "\n".join(str(u) for u in result.image_urls),
            str(result.request_id),
        )


class GMICloudTextToVideo(io.ComfyNode):  # type: ignore[misc]
    """Generate videos from text via GMI Cloud Request Queue (Veo 3.1, Kling, Wan)."""

    @classmethod
    def define_schema(cls) -> Any:
        return io.Schema(
            node_id="GMICloudTextToVideo",
            display_name="GMI Cloud Text to Video",
            category="GMI Cloud/Video",
            description=(
                "Generate video from a text prompt using Veo 3.1, Kling, or Wan on GMI Cloud."
            ),
            inputs=[
                io.String.Input("prompt", default="", multiline=True),
                io.Combo.Input(
                    "model",
                    options=list(TEXT_TO_VIDEO_MODEL_CHOICES),
                    default=TEXT_TO_VIDEO_MODEL_CHOICES[0],
                ),
                io.Combo.Input(
                    "aspect_ratio",
                    options=list(T2V_ASPECT_RATIO_CHOICES),
                    default="16:9",
                ),
                io.Combo.Input(
                    "resolution",
                    options=list(VIDEO_RESOLUTION_CHOICES),
                    default="720p",
                ),
                io.Int.Input("duration_seconds", default=6, min=2, max=30),
                CredentialsType.Input("credentials", optional=True),
                io.String.Input("negative_prompt", default="", multiline=True, optional=True),
                io.Boolean.Input("generate_audio", default=True, optional=True),
                io.Int.Input("seed", default=-1, min=-1, max=2147483647, optional=True),
                io.String.Input("custom_model_id", default="", optional=True),
                io.String.Input(
                    "extra_params_json",
                    default="{}",
                    multiline=True,
                    optional=True,
                ),
                io.Float.Input(
                    "poll_interval_seconds",
                    default=3.0,
                    min=0.5,
                    max=30.0,
                    step=0.5,
                    optional=True,
                ),
                io.Int.Input("max_wait_seconds", default=600, min=15, max=3600, optional=True),
            ],
            outputs=[
                io.Video.Output(display_name="video"),
                io.String.Output(display_name="video_url"),
                io.String.Output(display_name="request_id"),
            ],
        )

    @classmethod
    def fingerprint_inputs(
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

    @classmethod
    def execute(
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
    ) -> Any:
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
        return io.NodeOutput(
            to_comfy_video_v3(result.video_bytes),
            str(result.video_url),
            str(result.request_id),
        )


class GMICloudImageToVideo(io.ComfyNode):  # type: ignore[misc]
    """Animate ComfyUI IMAGE tensors via GMI Cloud's 2-step Upload API + Video Request Queue."""

    @classmethod
    def define_schema(cls) -> Any:
        return io.Schema(
            node_id="GMICloudImageToVideo",
            display_name="GMI Cloud Image to Video",
            category="GMI Cloud/Video",
            description=(
                "Automatically upload first_frame (and optional last_frame) to GMI Cloud and "
                "generate video with Veo 3.1, Kling, or Wan."
            ),
            inputs=[
                io.Image.Input("first_frame"),
                io.String.Input("prompt", default="", multiline=True),
                io.Combo.Input(
                    "model",
                    options=list(IMAGE_TO_VIDEO_MODEL_CHOICES),
                    default=IMAGE_TO_VIDEO_MODEL_CHOICES[0],
                ),
                io.Combo.Input(
                    "aspect_ratio",
                    options=list(I2V_ASPECT_RATIO_CHOICES),
                    default="adaptive",
                ),
                io.Combo.Input(
                    "resolution",
                    options=list(VIDEO_RESOLUTION_CHOICES),
                    default="720p",
                ),
                io.Int.Input("duration_seconds", default=6, min=2, max=30),
                CredentialsType.Input("credentials", optional=True),
                io.Image.Input("last_frame", optional=True),
                io.String.Input("negative_prompt", default="", multiline=True, optional=True),
                io.Boolean.Input("generate_audio", default=True, optional=True),
                io.Int.Input("seed", default=-1, min=-1, max=2147483647, optional=True),
                io.String.Input("custom_model_id", default="", optional=True),
                io.String.Input(
                    "extra_params_json",
                    default="{}",
                    multiline=True,
                    optional=True,
                ),
                io.Float.Input(
                    "poll_interval_seconds",
                    default=3.0,
                    min=0.5,
                    max=30.0,
                    step=0.5,
                    optional=True,
                ),
                io.Int.Input("max_wait_seconds", default=600, min=15, max=3600, optional=True),
            ],
            outputs=[
                io.Video.Output(display_name="video"),
                io.String.Output(display_name="video_url"),
                io.String.Output(display_name="request_id"),
            ],
        )

    @classmethod
    def fingerprint_inputs(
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

    @classmethod
    def execute(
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
    ) -> Any:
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
        return io.NodeOutput(
            to_comfy_video_v3(result.video_bytes),
            str(result.video_url),
            str(result.request_id),
        )


class GMICloudTextToSpeech(io.ComfyNode):  # type: ignore[misc]
    """Synthesize speech via GMI Cloud TTS models (Inworld TTS 2, MiniMax Speech, Chatterbox)."""

    @classmethod
    def define_schema(cls) -> Any:
        return io.Schema(
            node_id="GMICloudTextToSpeech",
            display_name="GMI Cloud Text to Speech",
            category="GMI Cloud/Audio",
            description=(
                "Synthesize speech audio using Inworld TTS 2, MiniMax Speech, or Chatterbox."
            ),
            inputs=[
                io.String.Input("text", default="", multiline=True),
                io.Combo.Input(
                    "model",
                    options=list(TTS_MODEL_CHOICES),
                    default=TTS_MODEL_CHOICES[0],
                ),
                io.String.Input(
                    "voice_id",
                    default="Dennis",
                    tooltip=(
                        "Inworld voices (Dennis, Ashley, Olivia, Alex, Sarah, Hana, Clive), "
                        "MiniMax voices (English_expressive_narrator), or Chatterbox voice_uuid."
                    ),
                ),
                CredentialsType.Input("credentials", optional=True),
                io.Float.Input(
                    "speaking_rate",
                    default=1.0,
                    min=0.5,
                    max=2.0,
                    step=0.05,
                    optional=True,
                ),
                io.Combo.Input(
                    "emotion",
                    options=list(TTS_EMOTION_CHOICES),
                    default="auto",
                    optional=True,
                ),
                io.Combo.Input(
                    "audio_format",
                    options=list(TTS_AUDIO_FORMAT_CHOICES),
                    default="wav",
                    optional=True,
                ),
                io.Int.Input("sample_rate", default=48000, min=8000, max=48000, optional=True),
                io.String.Input("custom_model_id", default="", optional=True),
                io.String.Input(
                    "extra_params_json",
                    default="{}",
                    multiline=True,
                    optional=True,
                ),
                io.Int.Input("max_wait_seconds", default=120, min=10, max=600, optional=True),
            ],
            outputs=[
                io.Audio.Output(display_name="audio"),
                io.String.Output(display_name="audio_url"),
                io.String.Output(display_name="request_id"),
            ],
        )

    @classmethod
    def fingerprint_inputs(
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

    @classmethod
    def execute(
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
    ) -> Any:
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
        return io.NodeOutput(
            to_comfy_audio(result.waveform_np, result.sample_rate),
            str(result.audio_url),
            str(result.request_id),
        )


class GMICloudLLMPromptEnhancer(io.ComfyNode):  # type: ignore[misc]
    """Expand or rewrite prompts using GMI Cloud LLM Inference or GMI Router (/autoroute)."""

    @classmethod
    def define_schema(cls) -> Any:
        return io.Schema(
            node_id="GMICloudLLMPromptEnhancer",
            display_name="GMI Cloud LLM Prompt Enhancer",
            category="GMI Cloud/LLM",
            description=(
                "Expand rough prompts using GMI Cloud's OpenAI-compatible LLM endpoint or "
                "GMI Router (/autoroute)."
            ),
            inputs=[
                io.String.Input("prompt", default="", multiline=True),
                io.Combo.Input(
                    "preset",
                    options=list(PROMPT_PRESET_CHOICES),
                    default=PROMPT_PRESET_CHOICES[0],
                ),
                io.Combo.Input(
                    "routing_mode",
                    options=list(ROUTING_MODE_CHOICES),
                    default=ROUTING_MODE_CHOICES[0],
                ),
                CredentialsType.Input("credentials", optional=True),
                io.String.Input("model", default=DEFAULT_LLM_MODEL, optional=True),
                io.String.Input("system_prompt", default="", multiline=True, optional=True),
                io.Float.Input(
                    "temperature",
                    default=0.7,
                    min=0.0,
                    max=2.0,
                    step=0.05,
                    optional=True,
                ),
                io.Int.Input("max_tokens", default=512, min=32, max=4096, optional=True),
            ],
            outputs=[
                io.String.Output(display_name="enhanced_prompt"),
                io.String.Output(display_name="selected_model"),
            ],
        )

    @classmethod
    def fingerprint_inputs(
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

    @classmethod
    def execute(
        cls,
        prompt: str,
        preset: str,
        routing_mode: str,
        credentials: GMICredentials | None = None,
        model: str = DEFAULT_LLM_MODEL,
        system_prompt: str = "",
        temperature: float = 0.7,
        max_tokens: int = 512,
    ) -> Any:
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
        return io.NodeOutput(result.enhanced_prompt, str(result.selected_model))


class GMICloudExtension(ComfyExtension):  # type: ignore[misc]
    """ComfyUI V3 extension registering all 6 GMI Cloud custom nodes."""

    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [
            GMICloudCredentials,
            GMICloudTextToImage,
            GMICloudTextToVideo,
            GMICloudImageToVideo,
            GMICloudTextToSpeech,
            GMICloudLLMPromptEnhancer,
        ]


async def comfy_entrypoint() -> GMICloudExtension:
    """ComfyUI V3 entrypoint returning the GMI Cloud extension."""
    return GMICloudExtension()
