"""Tests for PNG/tensor, WAV/audio, PyAV fallback, and atomic MP4 media codecs."""

from __future__ import annotations

import io
import struct
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from comfyui_gmicloud import media as media_mod
from comfyui_gmicloud.errors import GMIError, GMIProtocolError, GMIValidationError
from comfyui_gmicloud.media import (
    decode_audio_bytes,
    decode_images_to_numpy,
    image_batch_to_png_bytes_list,
    image_tensor_to_png_bytes,
    sanitize_filename_token,
    save_video_bytes,
    to_comfy_audio,
    to_comfy_image,
)
from tests.conftest import SAMPLE_MP4_BYTES, make_png_bytes, make_wav_bytes


def _make_ieee_float_wav_bytes() -> bytes:
    """Build a minimal RIFF/WAVE payload with wFormatTag=3 (IEEE float, non-PCM)."""
    samples = struct.pack("<4f", 0.0, 0.25, -0.25, 0.5)
    fmt_chunk = struct.pack("<4sIHHIIHH", b"fmt ", 16, 3, 1, 48000, 48000 * 4, 4, 32)
    data_chunk = struct.pack("<4sI", b"data", len(samples)) + samples
    riff_size = 4 + len(fmt_chunk) + len(data_chunk)
    return struct.pack("<4sI4s", b"RIFF", riff_size, b"WAVE") + fmt_chunk + data_chunk


def _install_fake_pyav(
    monkeypatch: pytest.MonkeyPatch,
    *,
    main_chunks: list[np.ndarray[Any, Any]],
    flushed_chunks: list[np.ndarray[Any, Any]],
    sample_rate: int = 48000,
) -> dict[str, int]:
    calls = {"flush_calls": 0}

    class FakeFrame:
        def __init__(self, arr: np.ndarray[Any, Any]) -> None:
            self._arr = arr
            self.sample_rate = sample_rate

        def to_ndarray(self) -> np.ndarray[Any, Any]:
            return self._arr

    class FakeResampler:
        def __init__(self, format: str) -> None:
            assert format == "fltp"

        def resample(self, frame: Any) -> list[FakeFrame]:
            if frame is None:
                calls["flush_calls"] += 1
                return [FakeFrame(a) for a in flushed_chunks]
            return [frame]

    class FakeStream:
        type = "audio"

    class FakeContainer:
        streams = (FakeStream(),)

        def __enter__(self) -> FakeContainer:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def decode(self, _stream: Any) -> list[FakeFrame]:
            return [FakeFrame(a) for a in main_chunks]

    fake_av = types.ModuleType("av")
    fake_av.open = lambda _buf: FakeContainer()  # type: ignore[attr-defined]
    fake_av.AudioResampler = FakeResampler  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "av", fake_av)
    return calls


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


def test_bfloat16_tensor_casts_to_float_before_numpy() -> None:
    class FakeBFloat16Tensor:
        dtype = "torch.bfloat16"

        def detach(self) -> FakeBFloat16Tensor:
            return self

        def cpu(self) -> FakeBFloat16Tensor:
            return self

        def float(self) -> FakeBFloat16Tensor:
            self.dtype = "torch.float32"
            return self

        def numpy(self) -> np.ndarray[Any, Any]:
            if self.dtype != "torch.float32":
                raise TypeError("Got unsupported ScalarType BFloat16")
            return np.full((1, 4, 4, 3), 0.5, dtype=np.float32)

    png = image_tensor_to_png_bytes(FakeBFloat16Tensor())
    assert png[:8] == b"\x89PNG\r\n\x1a\n"


def test_mixed_rgb_and_rgba_batch_promotes_to_rgba() -> None:
    rgb_png = make_png_bytes(8, 6, color=(255, 0, 0))
    rgba_png = make_png_bytes(8, 6, color=(0, 255, 0, 128))
    batch = decode_images_to_numpy([rgb_png, rgba_png])
    assert batch.shape == (2, 6, 8, 4)
    assert batch.dtype == np.float32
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


def test_truncated_pcm_wav_raises_protocol_error_not_value_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(media_mod, "_try_import_pyav", lambda: None)
    valid = make_wav_bytes(sample_rate=48000, channels=2, num_frames=10, sample_width=2)
    # Truncate 1 byte off the PCM data payload so it is misaligned to channels*sample_width.
    truncated = valid[:-1]
    with pytest.raises(GMIProtocolError, match=r"truncated|misaligned"):
        decode_audio_bytes(truncated)


def test_non_pcm_float_wav_falls_back_to_pyav_and_flushes_resampler(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    main = np.full((1, 4), 0.25, dtype=np.float32)
    tail = np.full((1, 2), -0.5, dtype=np.float32)
    calls = _install_fake_pyav(monkeypatch, main_chunks=[main], flushed_chunks=[tail])

    waveform, sr = decode_audio_bytes(_make_ieee_float_wav_bytes())
    assert calls["flush_calls"] == 1
    assert sr == 48000
    assert waveform.shape == (1, 1, 6)
    assert np.allclose(waveform[0, 0, :4], 0.25)
    assert np.allclose(waveform[0, 0, 4:], -0.5)


def test_decode_invalid_media_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(media_mod, "_try_import_pyav", lambda: None)
    with pytest.raises(GMIProtocolError):
        decode_images_to_numpy([])
    with pytest.raises(GMIProtocolError):
        decode_images_to_numpy([b"not-a-png"])
    with pytest.raises(GMIProtocolError):
        decode_audio_bytes(b"short")
    with pytest.raises(GMIError):
        decode_audio_bytes(b"ID3" + b"\x00" * 64)


def test_sanitize_filename_token_and_atomic_save_video_bytes(tmp_path: Path) -> None:
    assert sanitize_filename_token("../req/1234:weird") == "req_1234_weird"
    assert sanitize_filename_token("///", fallback="video") == "video"
    assert len(sanitize_filename_token("a" * 300)) == 128

    saved = save_video_bytes(
        SAMPLE_MP4_BYTES,
        request_id="../req/1234:weird",
        output_dir=tmp_path,
    )
    assert saved.parent == tmp_path
    assert saved.name == "gmicloud_req_1234_weird.mp4"
    assert saved.read_bytes() == SAMPLE_MP4_BYTES
    # No leftover temporary files after atomic os.replace
    assert list(tmp_path.iterdir()) == [saved]
    assert to_comfy_image(np.zeros((1, 2, 2, 3), dtype=np.float32)).shape == (1, 2, 2, 3)


def test_media_module_has_zero_comfyui_host_imports() -> None:
    src = Path(media_mod.__file__).read_text(encoding="utf-8")
    assert "folder_paths" not in src
    assert "comfy_api" not in src
    assert not hasattr(media_mod, "to_comfy_video_v3")
    assert isinstance(io.BytesIO(SAMPLE_MP4_BYTES), io.BytesIO)
