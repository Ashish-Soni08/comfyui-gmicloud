# Changelog

All notable changes to `comfyui-gmicloud` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0]

### Added

- **Six ComfyUI custom nodes** under the `GMI Cloud` category:
  - `GMICloudCredentials` (`GMI Cloud/Auth`): environment-first credential resolver (`GMI_API_KEY`, optional `GMI_ORG_ID`) with redacted representations and secret-safe workflow exports.
  - `GMICloudTextToImage` (`GMI Cloud/Image`): Gemini Image (`gemini-2.5-flash-image` default), Seedream 5.0 Lite/Pro, Seedream 4.0, GPT-Image 2, custom Request Queue model IDs, and automatic reference image upload.
  - `GMICloudTextToVideo` (`GMI Cloud/Video`): Google Veo 3.1 (Lite default, Fast, Standard), Kling 3.0 Turbo, Kling v3, Wan 3.0 / 3.0 Prime, and Wan 2.6.
  - `GMICloudImageToVideo` (`GMI Cloud/Video`): image-to-video generation with automatic two-step `/upload-url` handling for local ComfyUI `IMAGE` tensors (first frame and optional last frame).
  - `GMICloudTextToSpeech` (`GMI Cloud/Audio`): Inworld TTS 2 / 2 Flash, MiniMax Speech 2.8 / 2.6, and Chatterbox TTS returning ComfyUI native `AUDIO` tensors.
  - `GMICloudLLMPromptEnhancer` (`GMI Cloud/LLM`): OpenAI-compatible GMI Cloud LLM Inference and GMI Router (`balanced`, `quality`, `cost` routing modes).
- **Dual ComfyUI V3 & V1 entrypoint**: automatically exports V3 `comfy_entrypoint` when `comfy_api.latest` is available, with graceful V1 `NODE_CLASS_MAPPINGS` fallback for older ComfyUI installations.
- **Starter workflows** in `workflows/`:
  - `01_prompt_to_image.json`
  - `02_image_to_video.json`
  - `03_narrated_storyboard.json`
- **Offline verification suite**: 107 unit, HTTP round-trip, media codec, V1/V3 loader, and workflow schema tests with `ruff` and `mypy --strict` CI checks.
- **ComfyUI Registry & GitHub Release automation**: `.comfyignore` bundle filtering and tag-driven `.github/workflows/release.yml`.
