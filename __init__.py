"""ComfyUI custom node pack entrypoint for GMI Cloud.

Probes ``comfy_api.latest`` at import time:
- When available (modern ComfyUI V3): exports ONLY ``comfy_entrypoint`` so ComfyUI's
  loader activates V3 instead of shadowing it with V1 ``NODE_CLASS_MAPPINGS``.
- When unavailable (legacy ComfyUI): exports ``NODE_CLASS_MAPPINGS`` and
  ``NODE_DISPLAY_NAME_MAPPINGS`` as a graceful V1 fallback.
"""

from __future__ import annotations

import sys
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parent / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

try:
    import comfy_api.latest as _comfy_api_latest  # type: ignore[import-not-found]
except ImportError:
    _HAS_COMFY_V3 = False
else:
    _HAS_COMFY_V3 = _comfy_api_latest is not None

if _HAS_COMFY_V3:
    from comfyui_gmicloud.nodes_v3 import comfy_entrypoint

    __all__ = ["comfy_entrypoint"]
else:
    from comfyui_gmicloud.nodes_v1 import (
        NODE_CLASS_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS,
    )

    __all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
