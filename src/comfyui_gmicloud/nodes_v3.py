"""ComfyUI V3 node wrappers (comfy_api.latest) compiled from node_specs."""

from __future__ import annotations

import io as stdlib_io
from typing import Any

from comfy_api.latest import ComfyExtension, io  # type: ignore[import-not-found]

from comfyui_gmicloud.errors import GMIProtocolError
from comfyui_gmicloud.node_specs import (
    ALL_NODE_SPECS,
    FieldSpec,
    NodeSpec,
    OutputSpec,
    execute_node_spec,
    fingerprint_from_kwargs,
)

CredentialsType = io.Custom("GMI_CREDENTIALS")


def _format_video_v3(video_bytes: bytes, _request_id: str) -> Any:
    if not video_bytes:
        raise GMIProtocolError("Cannot wrap empty video bytes.")
    from comfy_api.latest import InputImpl

    return InputImpl.VideoFromFile(stdlib_io.BytesIO(video_bytes))


def _compile_v3_input(field: FieldSpec) -> Any:
    kwargs: dict[str, Any] = {}
    if not field.required:
        kwargs["optional"] = True
    if field.tooltip:
        kwargs["tooltip"] = field.tooltip

    if field.kind == "CREDENTIALS":
        return CredentialsType.Input(field.name, **kwargs)
    if field.kind == "IMAGE":
        return io.Image.Input(field.name, **kwargs)
    if field.kind == "STRING":
        kwargs["default"] = field.default
        if field.multiline:
            kwargs["multiline"] = True
        return io.String.Input(field.name, **kwargs)
    if field.kind == "COMBO":
        kwargs["options"] = list(field.options)
        kwargs["default"] = field.default
        return io.Combo.Input(field.name, **kwargs)
    if field.kind == "INT":
        kwargs["default"] = field.default
        if field.min_val is not None:
            kwargs["min"] = field.min_val
        if field.max_val is not None:
            kwargs["max"] = field.max_val
        if field.control_after_generate is not None:
            kwargs["control_after_generate"] = field.control_after_generate
        return io.Int.Input(field.name, **kwargs)
    if field.kind == "FLOAT":
        kwargs["default"] = field.default
        if field.min_val is not None:
            kwargs["min"] = field.min_val
        if field.max_val is not None:
            kwargs["max"] = field.max_val
        if field.step is not None:
            kwargs["step"] = field.step
        return io.Float.Input(field.name, **kwargs)
    if field.kind == "BOOLEAN":
        kwargs["default"] = field.default
        return io.Boolean.Input(field.name, **kwargs)
    raise AssertionError(f"Unhandled field kind: {field.kind!r}")


def _compile_v3_output(out: OutputSpec) -> Any:
    factory_map: dict[str, Any] = {
        "CREDENTIALS": CredentialsType,
        "IMAGE": io.Image,
        "VIDEO": io.Video,
        "AUDIO": io.Audio,
        "STRING": io.String,
    }
    return factory_map[out.kind].Output(display_name=out.name)


def _build_v3_node_class(spec: NodeSpec) -> type[Any]:
    @classmethod  # type: ignore[misc]
    def _define_schema(cls: type[Any]) -> Any:
        del cls
        return io.Schema(
            node_id=spec.node_id,
            display_name=spec.display_name,
            category=spec.category,
            description=spec.description,
            inputs=[_compile_v3_input(f) for f in spec.inputs],
            outputs=[_compile_v3_output(o) for o in spec.outputs],
        )

    @classmethod  # type: ignore[misc]
    def _execute(cls: type[Any], *args: Any, **kwargs: Any) -> Any:
        del cls
        outputs = execute_node_spec(spec, args, kwargs, video_formatter=_format_video_v3)
        return io.NodeOutput(*outputs)

    namespace: dict[str, Any] = {
        "__doc__": spec.description,
        "define_schema": _define_schema,
        "execute": _execute,
    }
    if spec.has_fingerprint:

        @classmethod  # type: ignore[misc]
        def _fingerprint_inputs(cls: type[Any], *args: Any, **kwargs: Any) -> str:
            del cls
            return fingerprint_from_kwargs(spec, args, kwargs)

        namespace["fingerprint_inputs"] = _fingerprint_inputs

    return type(spec.node_id, (io.ComfyNode,), namespace)


_V3_NODES_BY_ID: dict[str, type[Any]] = {
    spec.node_id: _build_v3_node_class(spec) for spec in ALL_NODE_SPECS
}

GMICloudCredentials = _V3_NODES_BY_ID["GMICloudCredentials"]
GMICloudTextToImage = _V3_NODES_BY_ID["GMICloudTextToImage"]
GMICloudTextToVideo = _V3_NODES_BY_ID["GMICloudTextToVideo"]
GMICloudImageToVideo = _V3_NODES_BY_ID["GMICloudImageToVideo"]
GMICloudTextToSpeech = _V3_NODES_BY_ID["GMICloudTextToSpeech"]
GMICloudLLMPromptEnhancer = _V3_NODES_BY_ID["GMICloudLLMPromptEnhancer"]

_V3_NODE_LIST: list[type[Any]] = [_V3_NODES_BY_ID[spec.node_id] for spec in ALL_NODE_SPECS]


class GMICloudExtension(ComfyExtension):  # type: ignore[misc]
    """ComfyUI V3 extension registering all 6 GMI Cloud custom nodes."""

    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return list(_V3_NODE_LIST)


async def comfy_entrypoint() -> GMICloudExtension:
    """ComfyUI V3 entrypoint returning the GMI Cloud extension."""
    return GMICloudExtension()
