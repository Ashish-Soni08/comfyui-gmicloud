"""Contract tests for every GMI Cloud model family payload adapter."""

from __future__ import annotations

import pytest

from comfyui_gmicloud.credentials import ModelId, PublicMediaUrl
from comfyui_gmicloud.errors import GMIValidationError
from comfyui_gmicloud.models import (
    DirectLlmTarget,
    ImageGenerationParams,
    ImageToVideoParams,
    RouterTarget,
    TextToSpeechParams,
    TextToVideoParams,
    build_image_payload,
    build_image_to_video_payload,
    build_prompt_enhancer_target,
    build_text_to_video_payload,
    build_tts_payload,
    resolve_system_prompt,
)

REF_URL_1 = PublicMediaUrl("https://storage.googleapis.com/gmi/frame1.png")
REF_URL_2 = PublicMediaUrl("https://storage.googleapis.com/gmi/frame2.png")


def test_image_payloads_per_family() -> None:
    mid, payload = build_image_payload(
        ImageGenerationParams(
            prompt="Redwood cabin",
            model="seedream-5.0-lite",
            aspect_or_size="16:9 (2560x1440)",
            num_images=2,
            watermark=False,
        ),
        reference_image_urls=(REF_URL_1,),
    )
    assert mid == ModelId("seedream-5.0-lite")
    assert payload == {
        "prompt": "Redwood cabin",
        "size": "2560x1440",
        "output_format": "png",
        "max_images": 2,
        "watermark": False,
        "image": [str(REF_URL_1)],
    }

    _, s4 = build_image_payload(
        ImageGenerationParams(
            prompt="Alpine lake",
            model="seedream-4-0-250828",
            aspect_or_size="2K",
            seed=42,
        )
    )
    assert s4["size"] == "2K"
    assert s4["seed"] == 42

    _, gpt = build_image_payload(
        ImageGenerationParams(
            prompt="Studio product shot",
            model="gpt-image-2-generate",
            aspect_or_size="3:2 (1536x1024)",
            quality="high",
            num_images=2,
        )
    )
    assert gpt == {
        "prompt": "Studio product shot",
        "size": "1536x1024",
        "quality": "high",
        "output_format": "png",
        "n": 2,
    }

    with pytest.raises(GMIValidationError, match="gpt-image-2-edit"):
        build_image_payload(
            ImageGenerationParams(prompt="Edit this", model="gpt-image-2-generate"),
            reference_image_urls=(REF_URL_1,),
        )

    _, gem = build_image_payload(
        ImageGenerationParams(
            prompt="Editorial portrait",
            model="gemini-2.5-flash-image",
            aspect_or_size="4:5 (1664x2080)",
        ),
        reference_image_urls=(REF_URL_1,),
    )
    assert gem == {
        "prompt": "Editorial portrait",
        "aspect_ratio": "4:5",
        "image": [str(REF_URL_1)],
    }


def test_veo31_camelcase_and_lite_4k_rejection() -> None:
    mid, t2v = build_text_to_video_payload(
        TextToVideoParams(
            prompt="Ocean waves at sunrise",
            model="veo-3.1-fast-generate-001",
            aspect_ratio="16:9",
            resolution="1080p",
            duration_seconds=8,
            negative_prompt="blurry",
            generate_audio=False,
            seed=7,
        )
    )
    assert mid == ModelId("veo-3.1-fast-generate-001")
    assert t2v == {
        "prompt": "Ocean waves at sunrise",
        "durationSeconds": 8,
        "resolution": "1080p",
        "generateAudio": False,
        "aspectRatio": "16:9",
        "negativePrompt": "blurry",
        "seed": 7,
    }

    _, i2v = build_image_to_video_payload(
        ImageToVideoParams(
            prompt="Camera pulls back smoothly",
            model="veo-3.1-generate-001",
            aspect_ratio="16:9",
            resolution="4k",
            duration_seconds=6,
        ),
        first_frame_url=REF_URL_1,
        last_frame_url=REF_URL_2,
    )
    assert i2v["image"] == str(REF_URL_1)
    assert i2v["lastFrame"] == str(REF_URL_2)
    assert i2v["resolution"] == "4k"

    with pytest.raises(GMIValidationError, match="4k"):
        build_text_to_video_payload(
            TextToVideoParams(
                prompt="Test",
                model="veo-3.1-lite-generate-001",
                resolution="4k",
                duration_seconds=6,
            )
        )


def test_kling_turbo_and_kling_v3_quirks() -> None:
    _, turbo_t2v = build_text_to_video_payload(
        TextToVideoParams(
            prompt="Neon street in rain",
            model="kling-3.0-turbo-t2v",
            aspect_ratio="9:16",
            resolution="1080p",
            duration_seconds=5,
        )
    )
    assert turbo_t2v == {
        "prompt": "Neon street in rain",
        "duration": "5",
        "resolution": "1080p",
        "aspect_ratio": "9:16",
    }

    # Kling 3.0 Turbo I2V uses first_frame (not image) and allows empty prompt
    _, turbo_i2v = build_image_to_video_payload(
        ImageToVideoParams(
            prompt="",
            model="kling-3.0-turbo-i2v",
            resolution="720p",
            duration_seconds=3,
        ),
        first_frame_url=REF_URL_1,
    )
    assert turbo_i2v == {
        "duration": "3",
        "resolution": "720p",
        "first_frame": str(REF_URL_1),
    }

    with pytest.raises(GMIValidationError, match="last_frame"):
        build_image_to_video_payload(
            ImageToVideoParams(model="kling-3.0-turbo-i2v", duration_seconds=3),
            first_frame_url=REF_URL_1,
            last_frame_url=REF_URL_2,
        )

    # Kling v3 maps resolution -> mode (std/pro/4k), sound on/off, and I2V uses image + image_tail
    _, kv3_i2v = build_image_to_video_payload(
        ImageToVideoParams(
            prompt="Wind rustles leaves",
            model="kling-v3-image-to-video",
            resolution="1080p",
            duration_seconds=10,
            negative_prompt="jitter",
            generate_audio=True,
        ),
        first_frame_url=REF_URL_1,
        last_frame_url=REF_URL_2,
    )
    assert kv3_i2v == {
        "prompt": "Wind rustles leaves",
        "negative_prompt": "jitter",
        "duration": "10",
        "mode": "pro",
        "sound": "on",
        "image": str(REF_URL_1),
        "image_tail": str(REF_URL_2),
    }


def test_wan3_uppercase_p_and_wan26_asterisk_size() -> None:
    _, wan3 = build_image_to_video_payload(
        ImageToVideoParams(
            prompt="Slow dolly through misty forest",
            model="wan3.0-video",
            aspect_ratio="adaptive",
            resolution="1080p",
            duration_seconds=12,
            seed=99,
        ),
        first_frame_url=REF_URL_1,
        last_frame_url=REF_URL_2,
    )
    assert wan3["resolution"] == "1080P"
    assert wan3["ratio"] == "adaptive"
    assert wan3["duration"] == 12
    assert wan3["first_frame"] == str(REF_URL_1)
    assert wan3["last_frame"] == str(REF_URL_2)
    assert wan3["seed"] == 99

    _, wan26 = build_text_to_video_payload(
        TextToVideoParams(
            prompt="Desert dunes",
            model="wan2.6-t2v",
            aspect_ratio="16:9",
            resolution="1080p",
            duration_seconds=10,
            generate_audio=True,
        )
    )
    assert wan26["size"] == "1920*1080"
    assert wan26["duration"] == 10
    assert wan26["audio"] is True


def test_tts_adapters_including_chatterbox_quirk() -> None:
    _, inworld = build_tts_payload(
        TextToSpeechParams(
            text="Hello world",
            model="inworld-tts-2",
            voice_id="Ashley",
            speaking_rate=1.15,
            audio_format="wav",
            sample_rate=48000,
        )
    )
    assert inworld == {
        "text": "Hello world",
        "voice_id": "Ashley",
        "audio_encoding": "WAV",
        "sample_rate_hertz": 48000,
        "speaking_rate": 1.15,
    }

    _, minimax = build_tts_payload(
        TextToSpeechParams(
            text="Calm narration",
            model="minimax-tts-speech-2.8-hd",
            voice_id="",
            emotion="calm",
            audio_format="wav",
            sample_rate=48000,
        )
    )
    assert minimax == {
        "text": "Calm narration",
        "voice_id": "English_expressive_narrator",
        "speed": 1.0,
        "emotion": "calm",
        "format": "mp3",
        "audio_sample_rate": "32000",
        "channel": "2",
    }

    _, chatterbox = build_tts_payload(
        TextToSpeechParams(
            text="Speak this line",
            model="Chatterbox-tts",
            voice_id="uuid-1234",
            audio_format="wav",
            sample_rate=48000,
        )
    )
    assert chatterbox == {
        "data": "Speak this line",
        "voice_uuid": "uuid-1234",
        "output_format": "wav",
        "sample_rate": 48000,
    }


def test_custom_model_and_extra_params_json_merge() -> None:
    mid, payload = build_image_payload(
        ImageGenerationParams(
            prompt="Cyberpunk street",
            model="custom",
            custom_model_id="Flux2-Dev",
            extra_params_json='{"steps": 28, "guidance_scale": 4.5}',
        )
    )
    assert mid == ModelId("Flux2-Dev")
    assert payload == {"prompt": "Cyberpunk street", "steps": 28, "guidance_scale": 4.5}

    with pytest.raises(GMIValidationError, match="custom_model_id"):
        build_image_payload(ImageGenerationParams(prompt="Hi", model="custom", custom_model_id=""))

    with pytest.raises(GMIValidationError, match="JSON object"):
        build_image_payload(
            ImageGenerationParams(prompt="Hi", extra_params_json='["not", "an", "object"]')
        )


def test_prompt_enhancer_target_union_and_presets() -> None:
    direct = build_prompt_enhancer_target("direct_model", "deepseek-ai/DeepSeek-V3-0324")
    assert direct == DirectLlmTarget(kind="direct", model=ModelId("deepseek-ai/DeepSeek-V3-0324"))

    router = build_prompt_enhancer_target("gmi_router_quality", "")
    assert router == RouterTarget(kind="router", mode="quality")

    assert "director of photography" in resolve_system_prompt("cinematic_video")
    assert resolve_system_prompt("custom_system_prompt", "Be terse.") == "Be terse."
    with pytest.raises(GMIValidationError, match="system_prompt"):
        resolve_system_prompt("custom_system_prompt", "   ")
