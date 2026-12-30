"""Tests for PNG/tensor, WAV/audio, and MP4 media codecs."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from comfyui_gmicloud.errors import GMIError, GMIProtocolError, GMIValidationError
from comfyui_gmicloud.media import (
    decode_audio_bytes,
    decode_images_to_numpy,
    image_batch_to_png_bytes_list,
    image_tensor_to_png_bytes,
    save_video_bytes,
    to_comfy_audio,
    to_comfy_image,
)
from tests.conftest import SAMPLE_MP4_BYTES, make_png_bytes, make_wav_bytes


def test_image_tensor_png_roundtrip() -> None:
    original = np.zeros((1, 6, 8, 3), dtype=np.float32)
    original[0, :, :, 0] = 0.25
    original[0, :, :, 1] = 0.5
    original[0, :, :, 2] = 1.0

    png = image_tensor_to_png_bytes(original)
    decoded = decode_images_to_numpy([png])
    assert decoded.shape == (1, 6, 8, 3)
    assert decoded.dtype == np.float32
    assert np.max(np.abs(decoded - original)) <= (1.0 / 255.0) + 1e-6


def test_mixed_rgb_and_rgba_batch_promotes_to_rgba() -> None:
    rgb_png = make_png_bytes(8, 6, color=(255, 0, 0))
    rgba_png = make_png_bytes(8, 6, color=(0, 255, 0, 128))
    batch = decode_images_to_numpy([rgb_png, rgba_png])
    assert batch.shape == (2, 6, 8, 4)
    assert batch.dtype == np.float32
    # Promoted RGB frame has opaque alpha = 1.0
    assert np.allclose(batch[0, :, :, 3], 1.0)
    assert np.allclose(batch[1, :, :, 3], 128.0 / 255.0, atol=1e-3)


def test_image_batch_to_png_bytes_list_handles_multiple_frames() -> None:
    arr = np.ones((2, 4, 4, 3), dtype=np.float32) * 0.5
    encoded = image_batch_to_png_bytes_list(arr)
    assert len(encoded) == 2
    assert all(b[:8] == b"\x89PNG\r\n\x1a\n" for b in encoded)

    with pytest.raises(GMIValidationError):
        image_tensor_to_png_bytes(np.zeros((0, 4, 4, 3), dtype=np.float32))


@pytest.mark.parametrize("sample_width", [1, 2, 3, 4])
def test_decode_pcm_wav_to_comfy_audio(sample_width: int) -> None:
    wav_bytes = make_wav_bytes(
        sample_rate=48000,
        channels=2,
        num_frames=240,
        sample_width=sample_width,
    )
    waveform, sr = decode_audio_bytes(wav_bytes)
    assert sr == 48000
    assert waveform.shape == (1, 2, 240)
    assert waveform.dtype == np.float32
    assert float(waveform.min()) >= -1.0
    assert float(waveform.max()) <= 1.0

    comfy_audio = to_comfy_audio(waveform, sr)
    assert comfy_audio["sample_rate"] == 48000
    assert comfy_audio["waveform"].shape == (1, 2, 240)


def test_decode_invalid_media_raises() -> None:
    with pytest.raises(GMIProtocolError):
        decode_images_to_numpy([])
    with pytest.raises(GMIProtocolError):
        decode_images_to_numpy([b"not-a-png"])
    with pytest.raises(GMIProtocolError):
        decode_audio_bytes(b"short")
    with pytest.raises(GMIError):
        decode_audio_bytes(b"ID3" + b"\x00" * 64)


def test_save_video_bytes_sanitizes_request_id(tmp_path: Path) -> None:
    saved = save_video_bytes(
        SAMPLE_MP4_BYTES,
        request_id="../req/1234:weird",
        output_dir=tmp_path,
    )
    assert saved.parent == tmp_path
    assert saved.name == "gmicloud_req_1234_weird.mp4"
    assert saved.read_bytes() == SAMPLE_MP4_BYTES
    assert to_comfy_image(np.zeros((1, 2, 2, 3), dtype=np.float32)).shape == (1, 2, 2, 3)
