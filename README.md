# comfyui-gmicloud

ComfyUI custom nodes for **GMI Cloud** covering four generative modalities behind a single `GMI_API_KEY`:

- **Image generation** (`GMICloudTextToImage`): Gemini Image (`gemini-2.5-flash-image` default), Seedream 5.0 Lite/Pro, Seedream 4.0, GPT-Image 2, plus custom Request Queue model IDs and automatic reference image upload.
- **Video generation** (`GMICloudTextToVideo`, `GMICloudImageToVideo`): Google Veo 3.1 (Lite default, Fast, Standard), Kling 3.0 Turbo, Kling v3, Wan 3.0 / 3.0 Prime, Wan 2.6, with automatic two-step `/upload-url` handling for local ComfyUI `IMAGE` tensors (first frame and optional last frame).
- **Audio & Text-to-Speech** (`GMICloudTextToSpeech`): Inworld TTS 2 / 2 Flash, MiniMax Speech 2.8 / 2.6, Chatterbox TTS, returning ComfyUI's native `AUDIO` dict (`{"waveform": Tensor[1, C, T], "sample_rate": int}`).
- **LLM Prompt Enhancement & GMI Router** (`GMICloudLLMPromptEnhancer`): OpenAI-compatible GMI Cloud LLM Inference (`https://api.gmi-serving.com/v1/chat/completions`) and GMI Router (`https://console.gmicloud.ai/api/v1/ie/recommendation/autoroute`) in `balanced`, `quality`, or `cost` mode.

## Features

- **Dual ComfyUI V3 & V1 support**: Probes `comfy_api.latest` at load time. Modern ComfyUI gets native V3 `io.ComfyNode` nodes (`comfy_entrypoint` + `VIDEO` output connectable directly to `SaveVideo`), without exporting `NODE_CLASS_MAPPINGS` to shadow V3. Older ComfyUI installations fall back automatically to V1 `NODE_CLASS_MAPPINGS`.
- **Zero-boilerplate model adapters**: Declarative `ModelSpec` registry handles GMI Cloud's per-family wire schemas (Veo camelCase fields, Kling string durations and `first_frame` / `image_tail`, Wan 3.0 uppercase `"1080P"` resolutions, Wan 2.6 `"1920*1080"` asterisk sizes, Chatterbox `data` / `voice_uuid`, and all documented `outcome` URL shapes), plus an `extra_params_json` + `custom` model ID escape hatch.
- **Native two-step Upload API**: Encodes ComfyUI `IMAGE` tensors to PNG in memory, requests a presigned URL via `POST /upload-url`, and `PUT`s raw bytes without leaking your `Authorization` header.
- **Safe workflow sharing**: Defaults to environment variables (`GMI_API_KEY`, optional `GMI_ORG_ID`) so exported ComfyUI workflow JSONs and PNG metadata never embed secrets.
- **Cost-conscious caching & cancellation**: Deterministic pixel-aware input fingerprinting (`fingerprint_inputs` / `IS_CHANGED`) caches fixed-seed calls inside ComfyUI, and polling checks ComfyUI's interrupt hook between sleep intervals.

## Installation

### Option 1: ComfyUI Registry (Recommended)

Install from the [ComfyUI Registry](https://registry.comfy.org/nodes/comfyui-gmicloud) using `comfy-cli`:

```bash
comfy node registry-install comfyui-gmicloud
```

You can also search for **GMI Cloud** (`comfyui-gmicloud`) in ComfyUI Manager, then restart ComfyUI. All 6 nodes appear under the **GMI Cloud** category.

### Option 2: Clone into ComfyUI `custom_nodes`

```bash
cd /path/to/ComfyUI/custom_nodes
git clone https://github.com/Ashish-Soni08/comfyui-gmicloud.git
cd comfyui-gmicloud
pip install -r requirements.txt
```

Restart ComfyUI. All 6 nodes appear under the **GMI Cloud** category.

### Option 3: Editable Python install (development & testing)

```bash
git clone https://github.com/Ashish-Soni08/comfyui-gmicloud.git
cd comfyui-gmicloud
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Quickstart & Credentials

1. Create an API key in the [GMI Cloud Console](https://console.gmicloud.ai).
2. Export `GMI_API_KEY` (and optionally `GMI_ORG_ID`) in the shell or service environment where ComfyUI runs:

```bash
export GMI_API_KEY="your-gmi-api-key"
# Optional:
export GMI_ORG_ID="your-organization-id"
```

3. Load any starter graph from `workflows/` directly into ComfyUI:
   - `workflows/01_prompt_to_image.json` — `GMICloudLLMPromptEnhancer` -> `GMICloudTextToImage` -> `SaveImage`
   - `workflows/02_image_to_video.json` — `GMICloudTextToImage` -> `GMICloudImageToVideo` (auto-upload via `/upload-url`) -> `SaveVideo` *(targets ComfyUI V3 `VIDEO` output)*
   - `workflows/03_narrated_storyboard.json` — GMI Router prompt + narration expansion -> `GMICloudTextToVideo` + `GMICloudTextToSpeech` -> `SaveVideo` + `SaveAudio` *(targets ComfyUI V3 `VIDEO` output)*

> **Security note:** Leave the `api_key` widget on `GMICloudCredentials` blank and rely on `GMI_API_KEY` so secrets are never written into saved ComfyUI workflow JSONs or image metadata.

## Nodes Reference

| Node ID | Display Name | Category | Key Inputs | Outputs |
| --- | --- | --- | --- | --- |
| `GMICloudCredentials` | GMI Cloud Credentials | `GMI Cloud/Auth` | `env_var_name` (`GMI_API_KEY`), optional `api_key`, `org_id`, `timeout_seconds` | `credentials` (`GMI_CREDENTIALS`) |
| `GMICloudTextToImage` | GMI Cloud Text to Image | `GMI Cloud/Image` | `prompt`, `model`, `aspect_or_size`, optional `reference_image`, `num_images`, `quality`, `seed`, `watermark`, `custom_model_id`, `extra_params_json` | `images` (`IMAGE`), `image_urls` (`STRING`), `request_id` (`STRING`) |
| `GMICloudTextToVideo` | GMI Cloud Text to Video | `GMI Cloud/Video` | `prompt`, `model`, `aspect_ratio`, `resolution`, `duration_seconds`, optional `negative_prompt`, `generate_audio`, `seed`, `custom_model_id`, `extra_params_json` | `video` (`VIDEO` in V3 / local MP4 `STRING` path in V1), `video_url` (`STRING`), `request_id` (`STRING`) |
| `GMICloudImageToVideo` | GMI Cloud Image to Video | `GMI Cloud/Video` | `first_frame` (`IMAGE`), `prompt`, `model`, `aspect_ratio`, `resolution`, `duration_seconds`, optional `last_frame` (`IMAGE`), `negative_prompt`, `generate_audio`, `seed` | `video` (`VIDEO` in V3 / local MP4 `STRING` path in V1), `video_url` (`STRING`), `request_id` (`STRING`) |
| `GMICloudTextToSpeech` | GMI Cloud Text to Speech | `GMI Cloud/Audio` | `text`, `model`, `voice_id` (leave blank for Inworld/MiniMax family default; required `voice_uuid` for Chatterbox), optional `speaking_rate`, `emotion`, `audio_format`, `sample_rate`, `custom_model_id`, `extra_params_json` | `audio` (`AUDIO`), `audio_url` (`STRING`), `request_id` (`STRING`) |
| `GMICloudLLMPromptEnhancer` | GMI Cloud LLM Prompt Enhancer | `GMI Cloud/LLM` | `prompt`, `preset`, `routing_mode` (`direct_model`, `gmi_router_balanced`, `gmi_router_quality`, `gmi_router_cost`), optional `model`, `system_prompt`, `temperature`, `max_tokens` (`temperature`/`max_tokens` apply to `direct_model` mode only) | `enhanced_prompt` (`STRING`), `selected_model` (`STRING`) |

## Architecture

```text
__init__.py                        # Probes comfy_api.latest -> exports V3 comfy_entrypoint OR V1 NODE_CLASS_MAPPINGS
src/comfyui_gmicloud/
├── errors.py                      # Typed exception hierarchy (auth, rate limit, validation, network, job failed/timeout, protocol)
├── credentials.py                 # Branded types + GMICredentials (redacted repr, header-injection, request_id & URL validation)
├── decoders.py                    # Boundary JSON decoders + discriminated JobState union + typed extract_media_urls()
├── client.py                      # Pure httpx RequestQueueClient & LlmClient (2-step upload, safe redirects, streaming download, poll loop)
├── models.py                      # Declarative ModelSpec registry for Image, T2V, I2V, TTS, and LLM prompt presets
├── media.py                       # Framework-free PNG/JPEG/WAV/PyAV/atomic-MP4 codecs
├── services.py                    # Framework-free orchestration functions (zero ComfyUI imports)
├── node_specs.py                  # Single declarative node catalog, pixel-aware fingerprinting, and shared runners
├── nodes_v3.py                    # Thin ComfyUI V3 io.ComfyNode compiler + GMICloudExtension
└── nodes_v1.py                    # Thin ComfyUI V1 fallback compiler + NODE_CLASS_MAPPINGS
```

## Verification & Testing

### Offline Automated Checks (Passes With Zero API Keys)

All unit, HTTP round-trip, media codec, V1/V3 loader, and workflow validation tests run strictly offline against an in-process local HTTP server:

```bash
ruff check .
ruff format --check .
mypy --strict src/comfyui_gmicloud
pytest -v
```

### Gated Live Verification Against GMI Cloud

Live API calls are **not** run during automated CI or default tests. Once `GMI_API_KEY` is configured, you can run the spend-capped live verification script (`scripts/verify_live.py`), which refuses to execute unless `--confirm-spend` is passed explicitly and enforces `--max-usd` (default `$1.50`):

```bash
export GMI_API_KEY="your-gmi-api-key"

# Cheap smoke check: model listing + direct LLM + GMI Router + gemini-2.5-flash-image + Inworld TTS 2
python3 scripts/verify_live.py --confirm-spend --skip-video --max-usd 0.20

# Full multimodal check including 2-step /upload-url + veo-3.1-lite-generate-001 (4s @ 720p)
python3 scripts/verify_live.py --confirm-spend --max-usd 1.50

# Optional: also run a 4s 720p veo-3.1-fast-generate-001 T2V check
python3 scripts/verify_live.py --confirm-spend --include-veo --max-usd 1.50
```

Downloaded live verification artifacts are saved under your system temp directory (`comfyui-gmicloud-live/`, outside the repository).

> **Model availability note:** Default node settings, starter workflows, and `scripts/verify_live.py` target models verified end-to-end against GMI Cloud (`deepseek-ai/DeepSeek-V3-0324`, GMI Router, `gemini-2.5-flash-image`, `veo-3.1-lite-generate-001`, and `inworld-tts-2`). Additional adapters (Seedream, Kling, Wan, GPT-Image 2, MiniMax, Chatterbox) are implemented from GMI Cloud API specs and remain subject to live worker availability.

## Releasing

Maintainers publish new versions to the ComfyUI Registry and GitHub Releases via `.github/workflows/release.yml`:

1. Bump `version` in `pyproject.toml` and `__version__` in `src/comfyui_gmicloud/__init__.py`.
2. Add the release entry to [CHANGELOG.md](CHANGELOG.md) and commit to `main`.
3. Create and push a matching semver tag (for example, `git tag v0.1.0 && git push origin v0.1.0`).

## License

MIT — see [LICENSE](LICENSE).
