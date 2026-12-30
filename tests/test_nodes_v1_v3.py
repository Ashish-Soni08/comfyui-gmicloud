"""Contract tests for ComfyUI V1/V3 nodes, conditional loader, and live verifier gate."""

from __future__ import annotations

import asyncio
import importlib.util
import io
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from comfyui_gmicloud.nodes_v1 import (
    NODE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS,
    GMICloudCredentialsNode,
    GMICloudImageToVideoNode,
    GMICloudLLMPromptEnhancerNode,
    GMICloudTextToImageNode,
    GMICloudTextToSpeechNode,
    GMICloudTextToVideoNode,
)
from tests.conftest import (
    SAMPLE_MP4_BYTES,
    MockHttpServer,
    RecordedRequest,
    make_png_bytes,
    make_wav_bytes,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _install_fake_comfy_api(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Install a minimal stub of comfy_api.latest matching ComfyUI V3's public contract."""
    comfy_api_pkg = types.ModuleType("comfy_api")
    latest_mod = types.ModuleType("comfy_api.latest")

    class FakeVideoFromFile:
        def __init__(self, stream: io.BytesIO) -> None:
            self.data = stream.read()

    class FakeInputImpl:
        VideoFromFile = FakeVideoFromFile

    class FakeComfyExtension:
        async def get_node_list(self) -> list[Any]:
            return []

    class FakeComfyNode:
        pass

    class FakeSchema:
        def __init__(self, **kwargs: Any) -> None:
            self.__dict__.update(kwargs)

    class FakeNodeOutput:
        def __init__(self, *args: Any) -> None:
            self.args = args

    class FakeTypeFactory:
        def __init__(self, type_name: str) -> None:
            self.type_name = type_name

        def Input(self, name: str, **kwargs: Any) -> dict[str, Any]:
            return {"kind": "input", "type": self.type_name, "name": name, **kwargs}

        def Output(self, **kwargs: Any) -> dict[str, Any]:
            return {"kind": "output", "type": self.type_name, **kwargs}

    class FakeIO:
        ComfyNode = FakeComfyNode
        Schema = FakeSchema
        NodeOutput = FakeNodeOutput
        String = FakeTypeFactory("STRING")
        Combo = FakeTypeFactory("COMBO")
        Int = FakeTypeFactory("INT")
        Float = FakeTypeFactory("FLOAT")
        Boolean = FakeTypeFactory("BOOLEAN")
        Image = FakeTypeFactory("IMAGE")
        Video = FakeTypeFactory("VIDEO")
        Audio = FakeTypeFactory("AUDIO")

        @staticmethod
        def Custom(type_name: str) -> FakeTypeFactory:
            return FakeTypeFactory(type_name)

    latest_mod.ComfyExtension = FakeComfyExtension  # type: ignore[attr-defined]
    latest_mod.io = FakeIO  # type: ignore[attr-defined]
    latest_mod.InputImpl = FakeInputImpl  # type: ignore[attr-defined]
    comfy_api_pkg.latest = latest_mod  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "comfy_api", comfy_api_pkg)
    monkeypatch.setitem(sys.modules, "comfy_api.latest", latest_mod)
    sys.modules.pop("comfyui_gmicloud.nodes_v3", None)
    return FakeVideoFromFile


def _load_root_init(module_name: str) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(module_name, REPO_ROOT / "__init__.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_conditional_root_loader_v1_fallback_when_comfy_api_absent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delitem(sys.modules, "comfy_api", raising=False)
    monkeypatch.delitem(sys.modules, "comfy_api.latest", raising=False)
    mod = _load_root_init("comfyui_gmicloud_root_v1_test")

    assert hasattr(mod, "NODE_CLASS_MAPPINGS")
    assert hasattr(mod, "NODE_DISPLAY_NAME_MAPPINGS")
    assert not hasattr(mod, "comfy_entrypoint")
    assert set(mod.NODE_CLASS_MAPPINGS.keys()) == {
        "GMICloudCredentials",
        "GMICloudTextToImage",
        "GMICloudTextToVideo",
        "GMICloudImageToVideo",
        "GMICloudTextToSpeech",
        "GMICloudLLMPromptEnhancer",
    }


def test_conditional_root_loader_v3_only_when_comfy_api_present(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_comfy_api(monkeypatch)
    mod = _load_root_init("comfyui_gmicloud_root_v3_test")

    # CRITICAL ComfyUI invariant: NODE_CLASS_MAPPINGS must NOT be exported when V3 is active.
    assert hasattr(mod, "comfy_entrypoint")
    assert not hasattr(mod, "NODE_CLASS_MAPPINGS")

    ext = asyncio.run(mod.comfy_entrypoint())
    nodes = asyncio.run(ext.get_node_list())
    node_ids = [n.define_schema().node_id for n in nodes]
    assert node_ids == [
        "GMICloudCredentials",
        "GMICloudTextToImage",
        "GMICloudTextToVideo",
        "GMICloudImageToVideo",
        "GMICloudTextToSpeech",
        "GMICloudLLMPromptEnhancer",
    ]


def _setup_full_mock_gmi(mock_server: MockHttpServer, secondary_server: MockHttpServer) -> None:
    png_bytes = make_png_bytes(8, 8, color=(100, 150, 200))
    wav_bytes = make_wav_bytes(sample_rate=48000, channels=2, num_frames=160)

    mock_server.add_json_route(
        "POST",
        "/api/v1/ie/requestqueue/apikey/upload-url",
        lambda _r: (
            200,
            {
                "upload_url": f"{secondary_server.base_url}/up/img.png",
                "public_url": f"{secondary_server.base_url}/pub/img.png",
            },
        ),
    )
    secondary_server.add_raw_route("PUT", "/up/img.png", lambda _r: (200, {}, b""))
    secondary_server.add_raw_route(
        "GET", "/out/img.png", lambda _r: (200, {"Content-Type": "image/png"}, png_bytes)
    )
    secondary_server.add_raw_route(
        "GET", "/out/vid.mp4", lambda _r: (200, {"Content-Type": "video/mp4"}, SAMPLE_MP4_BYTES)
    )
    secondary_server.add_raw_route(
        "GET", "/out/tts.wav", lambda _r: (200, {"Content-Type": "audio/wav"}, wav_bytes)
    )

    def submit(req: RecordedRequest) -> tuple[int, dict[str, object]]:
        model = req.json()["model"]
        if (
            model.startswith("seedream")
            or model.startswith("gpt-image")
            or model.startswith("gemini")
        ):
            outcome: dict[str, object] = {
                "media_urls": [{"id": "1", "url": f"{secondary_server.base_url}/out/img.png"}]
            }
        elif (
            model.startswith("inworld") or model.startswith("minimax") or model == "Chatterbox-tts"
        ):
            outcome = {"audio_url": f"{secondary_server.base_url}/out/tts.wav"}
        else:
            outcome = {"video_url": f"{secondary_server.base_url}/out/vid.mp4"}
        return 200, {
            "request_id": f"req-{model}",
            "model": model,
            "status": "success",
            "outcome": outcome,
        }

    mock_server.add_json_route("POST", "/api/v1/ie/requestqueue/apikey/requests", submit)
    mock_server.add_json_route(
        "POST",
        "/v1/chat/completions",
        lambda _r: (
            200,
            {
                "model": "deepseek-ai/DeepSeek-V3-0324",
                "choices": [{"message": {"role": "assistant", "content": "Cinematic prompt"}}],
            },
        ),
    )
    mock_server.add_json_route(
        "POST",
        "/api/v1/ie/recommendation/autoroute",
        lambda _r: (
            200,
            {
                "model": "Qwen/Qwen3-235B",
                "message": {"role": "assistant", "content": "Router prompt"},
                "routing_metadata": {"selected_model": "Qwen/Qwen3-235B"},
            },
        ),
    )


def test_all_six_v1_nodes_execute_and_fingerprint(
    mock_server: MockHttpServer,
    secondary_server: MockHttpServer,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _setup_full_mock_gmi(mock_server, secondary_server)
    monkeypatch.setenv("GMI_API_KEY", "env-key-123")
    creds = mock_server.make_credentials()

    assert len(NODE_CLASS_MAPPINGS) == 6
    assert len(NODE_DISPLAY_NAME_MAPPINGS) == 6
    for node_cls in NODE_CLASS_MAPPINGS.values():
        spec = node_cls.INPUT_TYPES()
        assert "required" in spec

    # 1. Credentials node
    (resolved_creds,) = GMICloudCredentialsNode().execute(env_var_name="GMI_API_KEY")
    assert str(resolved_creds.api_key) == "env-key-123"

    # 2. LLM Prompt Enhancer (Router mode)
    enhanced, selected_model = GMICloudLLMPromptEnhancerNode().execute(
        prompt="Observatory dome",
        preset="cinematic_video",
        routing_mode="gmi_router_balanced",
        credentials=creds,
    )
    assert enhanced == "Router prompt"
    assert selected_model == "Qwen/Qwen3-235B"

    # 3. Text to Image + IS_CHANGED caching semantics
    fp_rand_1 = GMICloudTextToImageNode.IS_CHANGED(
        prompt="Cabin", model="seedream-5.0-lite", aspect_or_size="1:1 (2048x2048)", seed=-1
    )
    fp_rand_2 = GMICloudTextToImageNode.IS_CHANGED(
        prompt="Cabin", model="seedream-5.0-lite", aspect_or_size="1:1 (2048x2048)", seed=-1
    )
    assert fp_rand_1 != fp_rand_2
    fp_fixed_1 = GMICloudTextToImageNode.IS_CHANGED(
        prompt="Cabin", model="seedream-5.0-lite", aspect_or_size="1:1 (2048x2048)", seed=42
    )
    fp_fixed_2 = GMICloudTextToImageNode.IS_CHANGED(
        prompt="Cabin", model="seedream-5.0-lite", aspect_or_size="1:1 (2048x2048)", seed=42
    )
    assert fp_fixed_1 == fp_fixed_2

    img_tensor, img_urls, img_req = GMICloudTextToImageNode().execute(
        prompt="Cabin",
        model="seedream-5.0-lite",
        aspect_or_size="1:1 (2048x2048)",
        credentials=creds,
    )
    assert img_tensor.shape == (1, 8, 8, 3)
    assert img_urls.endswith("/out/img.png")
    assert img_req == "req-seedream-5.0-lite"

    # 4. Text to Video (V1 returns saved local MP4 path)
    t2v_path, t2v_url, _ = GMICloudTextToVideoNode().execute(
        prompt="Waves",
        model="veo-3.1-fast-generate-001",
        aspect_ratio="16:9",
        resolution="720p",
        duration_seconds=6,
        credentials=creds,
    )
    assert Path(t2v_path).read_bytes() == SAMPLE_MP4_BYTES
    assert t2v_url.endswith("/out/vid.mp4")

    # 5. Image to Video (auto-upload IMAGE tensor -> /upload-url -> MP4)
    i2v_path, i2v_url, _ = GMICloudImageToVideoNode().execute(
        first_frame=img_tensor,
        prompt="Camera pan",
        model="kling-3.0-turbo-i2v",
        aspect_ratio="adaptive",
        resolution="720p",
        duration_seconds=3,
        credentials=creds,
    )
    assert Path(i2v_path).read_bytes() == SAMPLE_MP4_BYTES
    assert i2v_url.endswith("/out/vid.mp4")

    # 6. Text to Speech
    audio, audio_url, _ = GMICloudTextToSpeechNode().execute(
        text="Hello world",
        model="inworld-tts-2",
        voice_id="Dennis",
        credentials=creds,
    )
    assert audio["sample_rate"] == 48000
    assert audio["waveform"].shape == (1, 2, 160)
    assert audio_url.endswith("/out/tts.wav")


def test_all_six_v3_nodes_execute_with_video_from_file(
    mock_server: MockHttpServer,
    secondary_server: MockHttpServer,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_video_cls = _install_fake_comfy_api(monkeypatch)
    _setup_full_mock_gmi(mock_server, secondary_server)
    monkeypatch.setenv("GMI_API_KEY", "v3-env-key")
    creds = mock_server.make_credentials()

    from comfyui_gmicloud import nodes_v3

    (v3_creds,) = nodes_v3.GMICloudCredentials.execute(env_var_name="GMI_API_KEY").args
    assert str(v3_creds.api_key) == "v3-env-key"

    llm_out = nodes_v3.GMICloudLLMPromptEnhancer.execute(
        prompt="Lighthouse",
        preset="photorealistic_image",
        routing_mode="direct_model",
        credentials=creds,
    )
    assert llm_out.args == ("Cinematic prompt", "deepseek-ai/DeepSeek-V3-0324")

    img_out = nodes_v3.GMICloudTextToImage.execute(
        prompt="Lighthouse",
        model="seedream-5.0-lite",
        aspect_or_size="1:1 (2048x2048)",
        credentials=creds,
    )
    assert img_out.args[0].shape == (1, 8, 8, 3)

    t2v_out = nodes_v3.GMICloudTextToVideo.execute(
        prompt="Lighthouse waves",
        model="veo-3.1-fast-generate-001",
        aspect_ratio="16:9",
        resolution="720p",
        duration_seconds=6,
        credentials=creds,
    )
    assert isinstance(t2v_out.args[0], fake_video_cls)
    assert t2v_out.args[0].data == SAMPLE_MP4_BYTES

    i2v_out = nodes_v3.GMICloudImageToVideo.execute(
        first_frame=np.zeros((1, 4, 4, 3), dtype=np.float32),
        prompt="Slow zoom",
        model="wan3.0-video",
        aspect_ratio="adaptive",
        resolution="720p",
        duration_seconds=6,
        credentials=creds,
    )
    assert isinstance(i2v_out.args[0], fake_video_cls)
    assert i2v_out.args[0].data == SAMPLE_MP4_BYTES

    tts_out = nodes_v3.GMICloudTextToSpeech.execute(
        text="Welcome",
        model="inworld-tts-2",
        voice_id="Dennis",
        credentials=creds,
    )
    assert tts_out.args[0]["sample_rate"] == 48000
    assert tts_out.args[0]["waveform"].shape == (1, 2, 160)


def test_verify_live_script_safety_gates() -> None:
    script = REPO_ROOT / "scripts" / "verify_live.py"
    # Gate 1: Refuses without --confirm-spend
    res1 = subprocess.run(
        [sys.executable, str(script)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res1.returncode == 2
    assert "--confirm-spend" in res1.stderr

    # Gate 2: Refuses when GMI_API_KEY is missing
    res2 = subprocess.run(
        [sys.executable, str(script), "--confirm-spend"],
        capture_output=True,
        text=True,
        env={"PATH": "/usr/bin:/bin"},
        check=False,
    )
    assert res2.returncode == 2
    assert "GMI_API_KEY" in res2.stderr

    # Gate 3: Refuses when estimated spend exceeds --max-usd
    res3 = subprocess.run(
        [sys.executable, str(script), "--confirm-spend", "--max-usd", "0.10"],
        capture_output=True,
        text=True,
        env={"PATH": "/usr/bin:/bin", "GMI_API_KEY": "fake-key-never-sent"},
        check=False,
    )
    assert res3.returncode == 2
    assert "exceeds --max-usd" in res3.stderr
