"""GMI Cloud ComfyUI custom nodes — framework-free core package."""

from __future__ import annotations

from comfyui_gmicloud.client import LlmClient, RequestQueueClient
from comfyui_gmicloud.credentials import (
    ApiKey,
    GMICredentials,
    ModelId,
    OrgId,
    PublicMediaUrl,
    RequestId,
    resolve_credentials,
)
from comfyui_gmicloud.errors import (
    GMIApiError,
    GMIAuthError,
    GMIError,
    GMIJobFailedError,
    GMIJobTimeoutError,
    GMINetworkError,
    GMIProtocolError,
    GMIRateLimitError,
    GMIValidationError,
)
from comfyui_gmicloud.services import (
    ImageGenerationResult,
    PromptEnhancementResult,
    SpeechGenerationResult,
    VideoGenerationResult,
    enhance_prompt,
    generate_image,
    generate_image_to_video,
    generate_speech,
    generate_text_to_video,
)

__version__ = "0.1.0"

__all__ = [
    "ApiKey",
    "GMIApiError",
    "GMIAuthError",
    "GMICredentials",
    "GMIError",
    "GMIJobFailedError",
    "GMIJobTimeoutError",
    "GMINetworkError",
    "GMIProtocolError",
    "GMIRateLimitError",
    "GMIValidationError",
    "ImageGenerationResult",
    "LlmClient",
    "ModelId",
    "OrgId",
    "PromptEnhancementResult",
    "PublicMediaUrl",
    "RequestId",
    "RequestQueueClient",
    "SpeechGenerationResult",
    "VideoGenerationResult",
    "__version__",
    "enhance_prompt",
    "generate_image",
    "generate_image_to_video",
    "generate_speech",
    "generate_text_to_video",
    "resolve_credentials",
]
