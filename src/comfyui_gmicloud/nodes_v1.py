"""ComfyUI V1 fallback node wrappers (NODE_CLASS_MAPPINGS) compiled from node_specs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from comfyui_gmicloud.media import save_video_bytes
from comfyui_gmicloud.node_specs import (
    ALL_NODE_SPECS,
    FieldSpec,
    NodeSpec,
    comfy_interrupt_check,
    compute_node_fingerprint,
    execute_node_spec,
    fingerprint_from_kwargs,
)

__all__ = [
    "NODE_CLASS_MAPPINGS",
    "NODE_DISPLAY_NAME_MAPPINGS",
    "GMICloudCredentialsNode",
    "GMICloudImageToVideoNode",
    "GMICloudLLMPromptEnhancerNode",
    "GMICloudTextToImageNode",
    "GMICloudTextToSpeechNode",
    "GMICloudTextToVideoNode",
    "comfy_interrupt_check",
    "compute_node_fingerprint",
]


def _resolve_comfy_v1_output_dir() -> Path | None:
    try:
        import folder_paths  # type: ignore[import-not-found]
    except ImportError:
        return None
    return Path(folder_paths.get_output_directory())


def _format_video_v1(video_bytes: bytes, request_id: str) -> str:
    saved_path = save_video_bytes(
        video_bytes,
        request_id=request_id,
        output_dir=_resolve_comfy_v1_output_dir(),
    )
    return str(saved_path)


def _compile_v1_field(field: FieldSpec) -> tuple[Any, ...]:
    if field.kind == "IMAGE":
        return ("IMAGE",)
    if field.kind == "CREDENTIALS":
        return ("GMI_CREDENTIALS",)

    opts: dict[str, Any] = {"default": field.default}
    if field.kind == "STRING":
        opts["multiline"] = field.multiline
    if field.min_val is not None:
        opts["min"] = field.min_val
    if field.max_val is not None:
        opts["max"] = field.max_val
    if field.step is not None:
        opts["step"] = field.step
    if field.control_after_generate is not None:
        opts["control_after_generate"] = field.control_after_generate
    if field.tooltip:
        opts["tooltip"] = field.tooltip

    if field.kind == "COMBO":
        return (list(field.options), opts)
    return (field.kind, opts)


def _v1_return_type(kind: str) -> str:
    if kind == "VIDEO":
        return "STRING"
    if kind == "CREDENTIALS":
        return "GMI_CREDENTIALS"
    return kind


def _build_v1_node_class(spec: NodeSpec) -> type[Any]:
    @classmethod  # type: ignore[misc]
    def _input_types(cls: type[Any]) -> dict[str, dict[str, Any]]:
        del cls
        required = {f.name: _compile_v1_field(f) for f in spec.inputs if f.required}
        optional = {f.name: _compile_v1_field(f) for f in spec.inputs if not f.required}
        result: dict[str, dict[str, Any]] = {"required": required}
        if optional:
            result["optional"] = optional
        return result

    def _execute(self: Any, *args: Any, **kwargs: Any) -> tuple[Any, ...]:
        del self
        return execute_node_spec(spec, args, kwargs, video_formatter=_format_video_v1)

    namespace: dict[str, Any] = {
        "__doc__": spec.description,
        "CATEGORY": spec.category,
        "RETURN_TYPES": tuple(_v1_return_type(o.kind) for o in spec.outputs),
        "RETURN_NAMES": tuple(o.name for o in spec.outputs),
        "FUNCTION": "execute",
        "INPUT_TYPES": _input_types,
        "execute": _execute,
    }
    if spec.has_fingerprint:

        @classmethod  # type: ignore[misc]
        def _is_changed(cls: type[Any], *args: Any, **kwargs: Any) -> str:
            del cls
            return fingerprint_from_kwargs(spec, args, kwargs)

        namespace["IS_CHANGED"] = _is_changed

    return type(f"{spec.node_id}Node", (), namespace)


NODE_CLASS_MAPPINGS: dict[str, type[Any]] = {
    spec.node_id: _build_v1_node_class(spec) for spec in ALL_NODE_SPECS
}
NODE_DISPLAY_NAME_MAPPINGS: dict[str, str] = {
    spec.node_id: spec.display_name for spec in ALL_NODE_SPECS
}

GMICloudCredentialsNode = NODE_CLASS_MAPPINGS["GMICloudCredentials"]
GMICloudTextToImageNode = NODE_CLASS_MAPPINGS["GMICloudTextToImage"]
GMICloudTextToVideoNode = NODE_CLASS_MAPPINGS["GMICloudTextToVideo"]
GMICloudImageToVideoNode = NODE_CLASS_MAPPINGS["GMICloudImageToVideo"]
GMICloudTextToSpeechNode = NODE_CLASS_MAPPINGS["GMICloudTextToSpeech"]
GMICloudLLMPromptEnhancerNode = NODE_CLASS_MAPPINGS["GMICloudLLMPromptEnhancer"]
