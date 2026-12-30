#!/usr/bin/env python3
"""Gated live verification script for comfyui-gmicloud against GMI Cloud APIs.

Safety gates:
  - Refuses to make any network call unless --confirm-spend is passed explicitly.
  - Requires GMI_API_KEY in the environment (never reads committed keys).
  - Enforces a hard estimated budget cap via --max-usd (default: $1.50).
  - Writes downloaded verification artifacts to a system temp directory (outside repo).

Usage:
  export GMI_API_KEY="your-key"
  python3 scripts/verify_live.py --confirm-spend --max-usd 1.50
  python3 scripts/verify_live.py --confirm-spend --skip-video --max-usd 0.20
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import tempfile
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from comfyui_gmicloud.client import LlmClient, RequestQueueClient  # noqa: E402
from comfyui_gmicloud.credentials import resolve_credentials  # noqa: E402
from comfyui_gmicloud.media import (  # noqa: E402
    image_tensor_to_png_bytes,
    sanitize_filename_token,
    save_video_bytes,
)
from comfyui_gmicloud.models import (  # noqa: E402
    DEFAULT_LLM_MODEL,
    DirectLlmTarget,
    ImageGenerationParams,
    ImageToVideoParams,
    ModelId,
    PromptEnhancerParams,
    RouterTarget,
    TextToSpeechParams,
    TextToVideoParams,
)
from comfyui_gmicloud.services import (  # noqa: E402
    enhance_prompt,
    generate_image,
    generate_image_to_video,
    generate_speech,
    generate_text_to_video,
)

# Conservative worst-case per-step cost estimates (USD) for pre-flight budget gating.
_EST_LLM_USD = 0.01
_EST_IMAGE_USD = 0.04
_EST_TTS_USD = 0.01
_EST_I2V_USD = 0.20
_EST_VEO_T2V_USD = 0.60


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run gated end-to-end live verification against GMI Cloud APIs."
    )
    parser.add_argument(
        "--confirm-spend",
        action="store_true",
        help="Required explicit confirmation to spend live GMI Cloud credits.",
    )
    parser.add_argument(
        "--max-usd",
        type=float,
        default=1.50,
        help="Hard worst-case estimated spend cap in USD (default: 1.50).",
    )
    parser.add_argument(
        "--skip-video",
        action="store_true",
        help="Run only free model listing + LLM + Router + Image + TTS (~$0.07).",
    )
    parser.add_argument(
        "--include-veo",
        action="store_true",
        help="Also run a 4s 720p veo-3.1-fast-generate-001 T2V check if budget allows.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(tempfile.gettempdir()) / "comfyui-gmicloud-live",
        help="Directory outside the repo for downloaded artifacts.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if not args.confirm_spend:
        print(
            "REFUSED: Pass --confirm-spend to execute live GMI Cloud API calls.",
            file=sys.stderr,
        )
        return 2

    if not math.isfinite(args.max_usd) or args.max_usd <= 0:
        print("REFUSED: --max-usd must be a finite positive number.", file=sys.stderr)
        return 2

    if not os.environ.get("GMI_API_KEY", "").strip():
        print(
            "REFUSED: GMI_API_KEY environment variable is not set.",
            file=sys.stderr,
        )
        return 2

    # Account for both direct LLM and GMI Router calls plus image and TTS.
    planned_spend = (2 * _EST_LLM_USD) + _EST_IMAGE_USD + _EST_TTS_USD
    if not args.skip_video:
        planned_spend += _EST_I2V_USD
        if args.include_veo:
            planned_spend += _EST_VEO_T2V_USD

    if planned_spend > args.max_usd:
        print(
            f"REFUSED: Worst-case estimated spend (${planned_spend:.2f}) exceeds "
            f"--max-usd (${args.max_usd:.2f}). Pass --skip-video or raise --max-usd.",
            file=sys.stderr,
        )
        return 2

    creds = resolve_credentials()
    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Live verification starting (cap=${args.max_usd:.2f}, est=${planned_spend:.2f})")

    # 1. Free model catalog checks
    with RequestQueueClient(creds) as rq, LlmClient(creds) as llm:
        rq_models = rq.list_models()
        llm_models = llm.list_models()
        print(f"[1/6] Models listed: {len(rq_models)} Request Queue, {len(llm_models)} LLM")

        # 2. Direct LLM + GMI Router prompt enhancement
        direct_res = enhance_prompt(
            creds,
            PromptEnhancerParams(
                prompt="A brass lighthouse on a rocky coast at sunrise",
                target=DirectLlmTarget(kind="direct", model=ModelId(DEFAULT_LLM_MODEL)),
                preset="photorealistic_image",
                max_tokens=160,
            ),
            llm_client=llm,
        )
        router_res = enhance_prompt(
            creds,
            PromptEnhancerParams(
                prompt="Gentle waves beneath a lighthouse at sunrise",
                target=RouterTarget(kind="router", mode="balanced"),
                preset="cinematic_video",
                max_tokens=160,
            ),
            llm_client=llm,
        )
        print(
            f"[2/6] LLM OK (direct={direct_res.selected_model}, router={router_res.selected_model})"
        )

        # 3. Image generation (gemini-2.5-flash-image)
        img_res = generate_image(
            creds,
            ImageGenerationParams(
                prompt=direct_res.enhanced_prompt,
                model="gemini-2.5-flash-image",
                aspect_or_size="16:9",
                num_images=1,
            ),
            client=rq,
        )
        png_bytes = image_tensor_to_png_bytes(img_res.images_np)
        safe_img_id = sanitize_filename_token(str(img_res.request_id), fallback="image")
        img_path = out_dir / f"image_{safe_img_id}.png"
        img_path.write_bytes(png_bytes)
        print(
            f"[3/6] Image OK: shape={img_res.images_np.shape} dtype={img_res.images_np.dtype} "
            f"saved={img_path}"
        )

        # 4. Audio/TTS generation (inworld-tts-2)
        tts_res = generate_speech(
            creds,
            TextToSpeechParams(
                text="Welcome to the GMI Cloud ComfyUI custom node pack.",
                model="inworld-tts-2",
                voice_id="Dennis",
                audio_format="wav",
                sample_rate=48000,
            ),
            client=rq,
        )
        print(
            f"[4/6] TTS OK: waveform={tts_res.waveform_np.shape} sample_rate={tts_res.sample_rate}"
        )

        if args.skip_video:
            print("[5/6] Video steps skipped (--skip-video).")
            return 0

        # 5. Image-to-Video with automatic 2-step /upload-url (veo-3.1-lite-generate-001, 4s 720p)
        i2v_res = generate_image_to_video(
            creds,
            ImageToVideoParams(
                prompt=router_res.enhanced_prompt,
                model="veo-3.1-lite-generate-001",
                aspect_ratio="16:9",
                resolution="720p",
                duration_seconds=4,
                generate_audio=False,
            ),
            first_frame_bytes=png_bytes,
            client=rq,
        )
        i2v_path = save_video_bytes(
            i2v_res.video_bytes,
            request_id=str(i2v_res.request_id),
            output_dir=out_dir,
        )
        print(f"[5/6] I2V OK: {len(i2v_res.video_bytes)} bytes saved={i2v_path}")

        # 6. Optional Veo 3.1 Fast T2V check
        if args.include_veo:
            t2v_res = generate_text_to_video(
                creds,
                TextToVideoParams(
                    prompt=router_res.enhanced_prompt,
                    model="veo-3.1-fast-generate-001",
                    aspect_ratio="16:9",
                    resolution="720p",
                    duration_seconds=4,
                    generate_audio=False,
                ),
                client=rq,
            )
            t2v_path = save_video_bytes(
                t2v_res.video_bytes,
                request_id=str(t2v_res.request_id),
                output_dir=out_dir,
            )
            print(f"[6/6] Veo T2V OK: {len(t2v_res.video_bytes)} bytes saved={t2v_path}")
        else:
            print("[6/6] Veo T2V skipped (pass --include-veo to enable).")

    print("All live verification checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
