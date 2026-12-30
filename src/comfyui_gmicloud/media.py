"""Pure media codecs between GMI Cloud binary artifacts and ComfyUI IMAGE/AUDIO/MP4 types."""

from __future__ import annotations

import io
import os
import re
import tempfile
import wave
from collections.abc import Sequence
from pathlib import Path
from typing import Any, TypedDict

import numpy as np
from numpy.typing import NDArray
from PIL import Image, UnidentifiedImageError

from comfyui_gmicloud.errors import GMIError, GMIProtocolError, GMIValidationError

Float32Array = NDArray[np.float32]

_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9_-]+")


class ComfyAudio(TypedDict):
    """ComfyUI native AUDIO dictionary contract."""

    waveform: Any
    sample_rate: int


def sanitize_filename_token(
    token: str,
    *,
    fallback: str = "artifact",
    max_length: int = 128,
) -> str:
    """Sanitize an untrusted identifier into a safe, bounded single-component filename token."""
    cleaned = _SAFE_FILENAME_RE.sub("_", token).strip("_")[:max_length].strip("_")
    return cleaned or fallback


def _try_import_torch() -> Any | None:
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError:
        return None
    return torch


def _try_import_pyav() -> Any | None:
    try:
        import av  # type: ignore[import-not-found]
    except ImportError:
        return None
    return av


def _image_to_numpy(image: Any) -> NDArray[Any]:
    if hasattr(image, "detach") and hasattr(image, "cpu") and hasattr(image, "numpy"):
        tensor = image.detach().cpu()
        # PyTorch bfloat16 tensors cannot convert directly to NumPy without casting to float32.
        if "bfloat16" in str(getattr(tensor, "dtype", "")) and hasattr(tensor, "float"):
            tensor = tensor.float()
        arr: NDArray[Any] = tensor.numpy()
        return arr
    return np.asarray(image)


def image_batch_to_png_bytes_list(image: Any) -> tuple[bytes, ...]:
    """Encode all frames in a ComfyUI IMAGE tensor ([B, H, W, C] or [H, W, C]) into PNG bytes."""
    arr = _image_to_numpy(image)
    if arr.ndim == 4:
        if arr.shape[0] < 1:
            raise GMIValidationError("IMAGE tensor batch is empty.")
        return tuple(image_tensor_to_png_bytes(arr[i]) for i in range(arr.shape[0]))
    return (image_tensor_to_png_bytes(arr),)


def image_tensor_to_png_bytes(image: Any) -> bytes:
    """Encode a ComfyUI IMAGE tensor ([B, H, W, C] or [H, W, C]) into PNG bytes.

    Takes the first frame if a batch is passed.
    """
    arr = _image_to_numpy(image)
    if arr.ndim == 4:
        if arr.shape[0] < 1:
            raise GMIValidationError("IMAGE tensor batch is empty.")
        arr = arr[0]
    if arr.ndim != 3 or arr.shape[2] not in (1, 3, 4):
        raise GMIValidationError(
            f"Expected IMAGE tensor with shape [B, H, W, C] or [H, W, C] (C in 1,3,4), "
            f"got shape {arr.shape}."
        )

    if np.issubdtype(arr.dtype, np.floating):
        uint8_arr = np.clip(np.rint(arr * 255.0), 0.0, 255.0).astype(np.uint8)
    else:
        uint8_arr = np.clip(arr, 0, 255).astype(np.uint8)

    channels = uint8_arr.shape[2]
    if channels == 1:
        pil_img = Image.fromarray(uint8_arr[:, :, 0], mode="L").convert("RGB")
    elif channels == 3:
        pil_img = Image.fromarray(uint8_arr, mode="RGB")
    else:
        pil_img = Image.fromarray(uint8_arr, mode="RGBA")

    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    return buf.getvalue()


def decode_images_to_numpy(image_bytes_list: Sequence[bytes]) -> Float32Array:
    """Decode one or more PNG/JPEG/WebP byte buffers into float32 [B, H, W, C] in [0.0, 1.0].

    If a batch contains both RGB and RGBA frames, RGB frames are promoted to RGBA
    with alpha=255 so the returned batch has uniform channel count.
    """
    if not image_bytes_list:
        raise GMIProtocolError("Cannot decode empty image list.")

    decoded: list[Image.Image] = []
    has_alpha = False

    for idx, raw in enumerate(image_bytes_list):
        try:
            with Image.open(io.BytesIO(raw)) as img:
                img.load()
                if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
                    converted = img.convert("RGBA")
                    has_alpha = True
                else:
                    converted = img.convert("RGB")
                decoded.append(converted)
        except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError) as exc:
            raise GMIProtocolError(f"Failed to decode image artifact #{idx + 1}: {exc}") from exc

    target_mode = "RGBA" if has_alpha else "RGB"
    target_size = decoded[0].size

    frames: list[Float32Array] = []
    for decoded_img in decoded:
        if decoded_img.mode != target_mode:
            decoded_img = decoded_img.convert(target_mode)
        if decoded_img.size != target_size:
            decoded_img = decoded_img.resize(target_size, Image.Resampling.LANCZOS)
        frame = np.asarray(decoded_img, dtype=np.float32) / 255.0
        frames.append(frame)

    return np.stack(frames, axis=0).astype(np.float32, copy=False)


def to_comfy_image(array: Float32Array) -> Any:
    """Convert float32 [B, H, W, C] numpy array to torch.Tensor when torch is installed."""
    torch = _try_import_torch()
    if torch is not None:
        return torch.from_numpy(np.ascontiguousarray(array))
    return array


def _decode_pcm_wav(audio_bytes: bytes) -> tuple[Float32Array, int]:
    try:
        with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
            channels = wf.getnchannels()
            sample_width = wf.getsampwidth()
            sample_rate = wf.getframerate()
            num_frames = wf.getnframes()
            raw_frames = wf.readframes(num_frames)
    except (wave.Error, EOFError, OSError) as exc:
        raise GMIProtocolError(f"Invalid WAV audio payload: {exc}") from exc

    if channels < 1 or sample_rate < 1 or num_frames < 1 or not raw_frames:
        raise GMIProtocolError("WAV audio payload contains no audio samples.")
    if sample_width not in (1, 2, 3, 4):
        raise GMIProtocolError(f"Unsupported WAV sample width: {sample_width} bytes.")

    frame_bytes = channels * sample_width
    if len(raw_frames) % frame_bytes != 0:
        raise GMIProtocolError(
            f"WAV audio payload is truncated or misaligned ({len(raw_frames)} bytes for "
            f"{channels} channels x {sample_width}-byte samples)."
        )

    try:
        if sample_width == 1:
            samples = (np.frombuffer(raw_frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        elif sample_width == 2:
            samples = np.frombuffer(raw_frames, dtype="<i2").astype(np.float32) / 32768.0
        elif sample_width == 3:
            raw_u8 = np.frombuffer(raw_frames, dtype=np.uint8).reshape(-1, 3)
            signed = (
                raw_u8[:, 0].astype(np.int32)
                | (raw_u8[:, 1].astype(np.int32) << 8)
                | (raw_u8[:, 2].astype(np.int32) << 16)
            )
            signed = np.where(signed & 0x800000, signed - 0x1000000, signed)
            samples = signed.astype(np.float32) / 8388608.0
        else:
            samples = np.frombuffer(raw_frames, dtype="<i4").astype(np.float32) / 2147483648.0

        interleaved = samples.reshape(-1, channels)
    except ValueError as exc:
        raise GMIProtocolError(f"Invalid WAV sample buffer: {exc}") from exc

    planar = np.transpose(interleaved, (1, 0))  # [C, T]
    waveform = np.clip(planar[np.newaxis, :, :], -1.0, 1.0).astype(np.float32, copy=False)
    return waveform, int(sample_rate)


def _append_resampled_frames(frames: Sequence[Any], chunks: list[Float32Array]) -> None:
    for resampled in frames:
        arr = np.asarray(resampled.to_ndarray(), dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[np.newaxis, :]
        if arr.size > 0:
            chunks.append(arr)


def _decode_audio_with_pyav(audio_bytes: bytes) -> tuple[Float32Array, int]:
    av = _try_import_pyav()
    if av is None:
        raise GMIError(
            "Decoding non-WAV audio (MP3/FLAC) requires PyAV ('av'), which is bundled with "
            "ComfyUI. Install 'av' or choose audio_format='wav'."
        )

    try:
        chunks: list[Float32Array] = []
        sample_rate = 0
        with av.open(io.BytesIO(audio_bytes)) as container:
            audio_streams = [s for s in container.streams if s.type == "audio"]
            if not audio_streams:
                raise GMIProtocolError("Audio container has no audio stream.")
            stream = audio_streams[0]
            resampler = av.AudioResampler(format="fltp")
            for frame in container.decode(stream):
                sample_rate = int(frame.sample_rate)
                _append_resampled_frames(resampler.resample(frame), chunks)
            # Flush buffered resampler tail at EOF so trailing samples are never lost.
            flushed = resampler.resample(None)
            if flushed:
                _append_resampled_frames(flushed, chunks)

        if not chunks or sample_rate <= 0:
            raise GMIProtocolError("Decoded audio stream contained zero samples.")

        combined = np.concatenate(chunks, axis=1)  # [C, T]
    except GMIError:
        raise
    except Exception as exc:
        raise GMIProtocolError(f"Failed to decode audio bytes via PyAV: {exc}") from exc

    waveform = np.clip(combined[np.newaxis, :, :], -1.0, 1.0).astype(np.float32, copy=False)
    return waveform, sample_rate


def decode_audio_bytes(audio_bytes: bytes) -> tuple[Float32Array, int]:
    """Decode WAV/MP3/FLAC bytes into (float32 [1, C, T], sample_rate)."""
    if len(audio_bytes) < 12:
        raise GMIProtocolError("Audio payload is too short to be valid audio.")
    if audio_bytes[:4] == b"RIFF" and audio_bytes[8:12] == b"WAVE":
        try:
            return _decode_pcm_wav(audio_bytes)
        except GMIProtocolError:
            if _try_import_pyav() is not None:
                return _decode_audio_with_pyav(audio_bytes)
            raise
    return _decode_audio_with_pyav(audio_bytes)


def to_comfy_audio(waveform: Float32Array, sample_rate: int) -> ComfyAudio:
    """Wrap (waveform [1, C, T], sample_rate) into ComfyUI's AUDIO dict contract."""
    torch = _try_import_torch()
    tensor_or_arr: Any = (
        torch.from_numpy(np.ascontiguousarray(waveform)) if torch is not None else waveform
    )
    return {"waveform": tensor_or_arr, "sample_rate": int(sample_rate)}


def resolve_video_output_dir(output_dir: Path | None = None) -> Path:
    """Resolve the target video directory (explicit path or a dedicated temp directory)."""
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        return output_dir
    fallback = Path(tempfile.gettempdir()) / "comfyui_gmicloud"
    fallback.mkdir(parents=True, exist_ok=True)
    return fallback


def save_video_bytes(
    video_bytes: bytes,
    *,
    request_id: str,
    output_dir: Path | None = None,
) -> Path:
    """Atomically persist MP4 bytes to disk under a sanitized filename derived from request_id."""
    if not video_bytes:
        raise GMIProtocolError("Cannot save empty video bytes.")
    target_dir = resolve_video_output_dir(output_dir)
    safe_id = sanitize_filename_token(request_id, fallback="video")
    path = target_dir / f"gmicloud_{safe_id}.mp4"

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=target_dir,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            tmp_file.write(video_bytes)
            tmp_file.flush()
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise
    return path
