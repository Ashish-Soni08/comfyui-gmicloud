"""Contract tests for every GMI Cloud model family payload adapter."""

from __future__ import annotations

import pytest

from comfyui_gmicloud.credentials import ModelId, PublicMediaUrl
from comfyui_gmicloud.errors import GMIValidationError
from comfyui_gmicloud.models import (
    IMAGE_MODEL_CHOICES,
    IMAGE_MODEL_REGISTRY,
    IMAGE_TO_VIDEO_MODEL_CHOICES,
    TEXT_TO_VIDEO_MODEL_CHOICES,
    TTS_MODEL_CHOICES,
    TTS_MODEL_REGISTRY,
    VIDEO_MODEL_REGISTRY,
    DirectLlmTarget,
    ImageGenerationParams,
    ImageToVideoParams,
    RouterTarget,
    TextToSpeechParams,
    TextToVideoParams,
    VideoGenerationParams,
    build_image_payload,
    build_image_to_video_payload,
    build_prompt_enhancer_target,
    build_text_to_video_payload,
    build_tts_payload,
    resolve_system_prompt,
)

REF_URL_1 = PublicMediaUrl("https://storage.googleapis.com/gmi/frame1.png")
REF_URL_2 = PublicMediaUrl("https://storage.googleapis.com/gmi/frame2.png")


def test_model_choices_are_derived_from_registries() -> None:
    assert (*IMAGE_MODEL_REGISTRY, "custom") == IMAGE_MODEL_CHOICES
    assert (*TTS_MODEL_REGISTRY, "custom") == TTS_MODEL_CHOICES
    assert (
        *(k for k, s in VIDEO_MODEL_REGISTRY.items() if s.supports_t2v),
        "custom",
    ) == TEXT_TO_VIDEO_MODEL_CHOICES
    assert (
        *(k for k, s in VIDEO_MODEL_REGISTRY.items() if s.supports_i2v),
        "custom",
    ) == IMAGE_TO_VIDEO_MODEL_CHOICES
    assert set(IMAGE_MODEL_REGISTRY).issubset(set(IMAGE_MODEL_CHOICES))


def test_default_models_target_live_verified_choices() -> None:
    assert IMAGE_MODEL_CHOICES[0] == "gemini-2.5-flash-image"
    assert TEXT_TO_VIDEO_MODEL_CHOICES[0] == "veo-3.1-lite-generate-001"
    assert IMAGE_TO_VIDEO_MODEL_CHOICES[0] == "veo-3.1-lite-generate-001"

    img_mid, img_payload = build_image_payload(ImageGenerationParams(prompt="Forest cabin"))
    assert img_mid == ModelId("gemini-2.5-flash-image")
    assert img_payload == {"prompt": "Forest cabin", "aspect_ratio": "1:1"}

    t2v_mid, t2v_payload = build_text_to_video_payload(TextToVideoParams(prompt="Ocean waves"))
    assert t2v_mid == ModelId("veo-3.1-lite-generate-001")
    assert t2v_payload["aspectRatio"] == "16:9"
    assert t2v_payload["resolution"] == "720p"

    i2v_mid, i2v_payload = build_image_to_video_payload(
        ImageToVideoParams(prompt="Gentle pan"),
        first_frame_url=REF_URL_1,
    )
    assert i2v_mid == ModelId("veo-3.1-lite-generate-001")
    assert i2v_payload["image"] == str(REF_URL_1)
    assert i2v_payload["resolution"] == "720p"


def test_image_payloads_per_family_and_seedream_batch_contracts() -> None:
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
        "sequential_image_generation": "auto",
        "image": [str(REF_URL_1)],
    }

    # Single-image Seedream omits sequential_image_generation
    _, s5_single = build_image_payload(
        ImageGenerationParams(
            prompt="Redwood cabin",
            model="seedream-5.0-lite",
            aspect_or_size="1:1 (2048x2048)",
            num_images=1,
        )
    )
    assert "sequential_image_generation" not in s5_single

    # Seedream 5.0 enforces 15 total images (refs + outputs)
    fourteen_refs = tuple(
        PublicMediaUrl(f"https://storage.googleapis.com/gmi/r{i}.png") for i in range(14)
    )
    with pytest.raises(GMIValidationError, match="<= 15"):
        build_image_payload(
            ImageGenerationParams(
                prompt="Too many total images",
                model="seedream-5.0-lite",
                aspect_or_size="2K",
                num_images=2,
            ),
            reference_image_urls=fourteen_refs,
        )

    # Seedream 5.0 rejects presets below 3,686,400 pixels pre-flight
    for small_preset in (
        "1:1 (1024x1024)",
        "16:9 (1920x1080)",
        "9:16 (1080x1920)",
        "4:5 (1664x2080)",
        "3:2 (1536x1024)",
    ):
        with pytest.raises(GMIValidationError, match="3,686,400"):
            build_image_payload(
                ImageGenerationParams(
                    prompt="Small",
                    model="seedream-5.0-lite",
                    aspect_or_size=small_preset,
                )
            )

    _, s4 = build_image_payload(
        ImageGenerationParams(
            prompt="Alpine lake",
            model="seedream-4-0-250828",
            aspect_or_size="2K",
            num_images=2,
            seed=42,
        )
    )
    assert s4["size"] == "2K"
    assert s4["seed"] == 42
    assert s4["sequential_image_generation"] == "auto"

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

    # GPT-Image 2 must reject 2K/3K instead of silently downgrading to 1024x1024
    for bad_size in ("2K", "3K"):
        with pytest.raises(GMIValidationError, match=bad_size):
            build_image_payload(
                ImageGenerationParams(
                    prompt="Studio", model="gpt-image-2-generate", aspect_or_size=bad_size
                )
            )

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

    # No silent fabrication on mismatched or invalid aspect_or_size
    with pytest.raises(GMIValidationError):
        build_image_payload(
            ImageGenerationParams(
                prompt="Bad size", model="seedream-5.0-lite", aspect_or_size="16:9"
            )
        )
    with pytest.raises(GMIValidationError):
        build_image_payload(
            ImageGenerationParams(
                prompt="Bad aspect", model="gemini-2.5-flash-image", aspect_or_size="2048x2048"
            )
        )


def test_veo31_camelcase_lite_4k_and_t2v_adaptive_rejection() -> None:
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

    # Veo 3.1 T2V must reject 'adaptive' instead of silently rewriting to '16:9'
    with pytest.raises(GMIValidationError, match="aspect_ratio"):
        build_text_to_video_payload(
            VideoGenerationParams(
                prompt="Ocean waves",
                model="veo-3.1-fast-generate-001",
                aspect_ratio="adaptive",
                resolution="720p",
                duration_seconds=6,
            )
        )

    # Veo 3.1 I2V accepts 'adaptive' (omits aspectRatio) and 4k on full model
    _, i2v = build_image_to_video_payload(
        ImageToVideoParams(
            prompt="Camera pulls back smoothly",
            model="veo-3.1-generate-001",
            aspect_ratio="adaptive",
            resolution="4k",
            duration_seconds=6,
        ),
        first_frame_url=REF_URL_1,
        last_frame_url=REF_URL_2,
    )
    assert "aspectRatio" not in i2v
    assert i2v["image"] == str(REF_URL_1)
    assert i2v["lastFrame"] == str(REF_URL_2)
    assert i2v["resolution"] == "4k"

    with pytest.raises(GMIValidationError, match="720p, 1080p"):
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


def test_wan3_uppercase_p_and_wan26_asterisk_sizes() -> None:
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

    # Documented 4:3 and 3:4 1080p sizes
    _, wan26_43 = build_text_to_video_payload(
        TextToVideoParams(
            prompt="Desert",
            model="wan2.6-t2v",
            aspect_ratio="4:3",
            resolution="1080p",
            duration_seconds=5,
        )
    )
    _, wan26_34 = build_text_to_video_payload(
        TextToVideoParams(
            prompt="Desert",
            model="wan2.6-t2v",
            aspect_ratio="3:4",
            resolution="1080p",
            duration_seconds=5,
        )
    )
    assert wan26_43["size"] == "1632*1248"
    assert wan26_34["size"] == "1248*1632"


def test_tts_adapters_default_voices_and_strict_validation() -> None:
    # Default voice_id="" resolves cleanly per family
    assert TextToSpeechParams(text="Hi").voice_id == ""

    _, inworld_default = build_tts_payload(
        TextToSpeechParams(text="Hello world", model="inworld-tts-2")
    )
    assert inworld_default["voice_id"] == "Dennis"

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

    # MiniMax rejects unsupported audio_format='wav' and sample_rate=48000 (no silent coercion)
    with pytest.raises(GMIValidationError, match="mp3"):
        build_tts_payload(
            TextToSpeechParams(
                text="Calm narration",
                model="minimax-tts-speech-2.8-hd",
                audio_format="wav",
                sample_rate=32000,
            )
        )
    with pytest.raises(GMIValidationError, match="sample_rate"):
        build_tts_payload(
            TextToSpeechParams(
                text="Calm narration",
                model="minimax-tts-speech-2.8-hd",
                audio_format="mp3",
                sample_rate=48000,
            )
        )

    _, minimax = build_tts_payload(
        TextToSpeechParams(
            text="Calm narration",
            model="minimax-tts-speech-2.8-hd",
            emotion="calm",
            audio_format="mp3",
            sample_rate=32000,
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

    # Chatterbox requires explicit voice_uuid and rejects unsupported 'flac'
    with pytest.raises(GMIValidationError, match="voice_uuid"):
        build_tts_payload(TextToSpeechParams(text="Speak", model="Chatterbox-tts"))
    with pytest.raises(GMIValidationError, match="wav"):
        build_tts_payload(
            TextToSpeechParams(
                text="Speak",
                model="Chatterbox-tts",
                voice_id="uuid-1234",
                audio_format="flac",
            )
        )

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
