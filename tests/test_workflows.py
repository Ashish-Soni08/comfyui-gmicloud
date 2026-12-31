"""Strict V3 & V1 schema validation tests for bundled ComfyUI starter workflow JSON files."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from comfyui_gmicloud.node_specs import WIDGET_FIELD_KINDS
from comfyui_gmicloud.nodes_v1 import NODE_CLASS_MAPPINGS
from tests.test_nodes_v1_v3 import install_fake_comfy_api

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKFLOW_FILES = sorted((REPO_ROOT / "workflows").glob("*.json"))

BUILTIN_COMFY_SINKS: dict[str, dict[str, str]] = {
    "SaveImage": {"images": "IMAGE"},
    "SaveVideo": {"video": "VIDEO"},
    "SaveAudio": {"audio": "AUDIO"},
}


def _assert_widget_value_matches_schema(
    node_type: str,
    inp: dict[str, Any],
    val: Any,
) -> None:
    kind = inp["type"]
    name = inp["name"]
    if kind == "STRING":
        assert isinstance(val, str), f"{node_type}.{name} expected str, got {val!r}"
        if name == "extra_params_json":
            parsed = json.loads(val)
            assert isinstance(parsed, dict), f"{node_type}.extra_params_json must be a JSON object"
    elif kind == "COMBO":
        assert val in inp["options"], f"{node_type}.{name}={val!r} not in {inp['options']}"
    elif kind == "INT":
        assert isinstance(val, int) and not isinstance(val, bool), (
            f"{node_type}.{name} expected int, got {val!r}"
        )
        if "min" in inp:
            assert val >= inp["min"], f"{node_type}.{name}={val} < min {inp['min']}"
        if "max" in inp:
            assert val <= inp["max"], f"{node_type}.{name}={val} > max {inp['max']}"
    elif kind == "FLOAT":
        assert isinstance(val, (int, float)) and not isinstance(val, bool), (
            f"{node_type}.{name} expected float, got {val!r}"
        )
        if "min" in inp:
            assert val >= inp["min"], f"{node_type}.{name}={val} < min {inp['min']}"
        if "max" in inp:
            assert val <= inp["max"], f"{node_type}.{name}={val} > max {inp['max']}"
    elif kind == "BOOLEAN":
        assert isinstance(val, bool), f"{node_type}.{name} expected bool, got {val!r}"


def test_expected_three_workflows_exist() -> None:
    names = [p.name for p in WORKFLOW_FILES]
    assert names == [
        "01_prompt_to_image.json",
        "02_image_to_video.json",
        "03_narrated_storyboard.json",
    ]


def test_starter_workflows_use_live_verified_models() -> None:
    expected_by_type = {
        "GMICloudTextToImage": "gemini-2.5-flash-image",
        "GMICloudTextToVideo": "veo-3.1-lite-generate-001",
        "GMICloudImageToVideo": "veo-3.1-lite-generate-001",
        "GMICloudTextToSpeech": "inworld-tts-2",
    }
    for workflow_path in WORKFLOW_FILES:
        text = workflow_path.read_text(encoding="utf-8")
        assert "seedream-5.0-lite" not in text
        assert "kling-3.0-turbo-i2v" not in text
        raw = json.loads(text)
        for node in raw["nodes"]:
            node_type = node["type"]
            if node_type in expected_by_type:
                assert node["widgets_values"][1] == expected_by_type[node_type], (
                    f"{workflow_path.name} node {node['id']} ({node_type}) should use "
                    f"{expected_by_type[node_type]!r}, got {node['widgets_values'][1]!r}"
                )


@pytest.mark.parametrize("workflow_path", WORKFLOW_FILES, ids=lambda p: p.name)
def test_workflow_v3_schema_widgets_links_and_secret_hygiene(
    workflow_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_fake_comfy_api(monkeypatch)
    from comfyui_gmicloud import nodes_v3

    v3_schemas = {
        cls.define_schema().node_id: cls.define_schema()
        for cls in (
            nodes_v3.GMICloudCredentials,
            nodes_v3.GMICloudTextToImage,
            nodes_v3.GMICloudTextToVideo,
            nodes_v3.GMICloudImageToVideo,
            nodes_v3.GMICloudTextToSpeech,
            nodes_v3.GMICloudLLMPromptEnhancer,
        )
    }

    raw = json.loads(workflow_path.read_text(encoding="utf-8"))
    nodes: list[dict[str, Any]] = raw["nodes"]
    links: list[list[Any]] = raw["links"]

    node_by_id = {n["id"]: n for n in nodes}
    assert len(node_by_id) == len(nodes)

    for node in nodes:
        node_type = node["type"]
        if node_type in v3_schemas:
            schema = v3_schemas[node_type]
            v1_cls = NODE_CLASS_MAPPINGS[node_type]

            # 1. Outputs match V3 schema names AND types (e.g., VIDEO for SaveVideo workflows)
            out_names = [o["name"] for o in node["outputs"]]
            out_types = [o["type"] for o in node["outputs"]]
            assert out_names == [o["display_name"] for o in schema.outputs]
            assert out_types == [o["type"] for o in schema.outputs]
            assert out_names == list(v1_cls.RETURN_NAMES)

            # 2. Input sockets match V3 schema inputs; linked widget inputs carry "widget" metadata
            schema_inputs_by_name = {inp["name"]: inp for inp in schema.inputs}
            for node_in in node["inputs"]:
                in_name = node_in["name"]
                assert in_name in schema_inputs_by_name, (
                    f"{workflow_path.name} node {node['id']} "
                    f"({node_type}) unknown input {in_name!r}"
                )
                schema_inp = schema_inputs_by_name[in_name]
                assert node_in["type"] == schema_inp["type"]
                if schema_inp["type"] in WIDGET_FIELD_KINDS:
                    assert node_in.get("widget") == {"name": in_name}, (
                        f"{workflow_path.name} node {node['id']} ({node_type}) linked widget "
                        f"input {in_name!r} is missing widget metadata"
                    )

            # 3. widgets_values aligns 1:1 with V3 widget inputs (and seed has no auto-control)
            widget_inputs = [inp for inp in schema.inputs if inp["type"] in WIDGET_FIELD_KINDS]
            for inp in widget_inputs:
                if inp["name"] == "seed":
                    assert inp.get("control_after_generate") is False

            widgets = node["widgets_values"]
            assert len(widgets) == len(widget_inputs), (
                f"{workflow_path.name} node {node['id']} ({node_type}) has {len(widgets)} "
                f"widgets_values, expected {len(widget_inputs)}"
            )
            for inp, val in zip(widget_inputs, widgets, strict=True):
                _assert_widget_value_matches_schema(node_type, inp, val)

            # 4. Secret hygiene: GMICloudCredentials never ships with an embedded API key
            if node_type == "GMICloudCredentials":
                assert widgets[0] == "GMI_API_KEY"
                assert widgets[1] == ""
        else:
            assert node_type in BUILTIN_COMFY_SINKS, f"Unknown node type: {node_type}"
            expected_inputs = BUILTIN_COMFY_SINKS[node_type]
            for node_in in node["inputs"]:
                assert expected_inputs.get(node_in["name"]) == node_in["type"]

    for link in links:
        link_id, src_id, src_slot, dst_id, dst_slot, link_type = link
        assert src_id in node_by_id, f"Link {link_id} references missing source node {src_id}"
        assert dst_id in node_by_id, f"Link {link_id} references missing target node {dst_id}"

        src_node = node_by_id[src_id]
        dst_node = node_by_id[dst_id]

        src_out = src_node["outputs"][src_slot]
        dst_in = dst_node["inputs"][dst_slot]
        assert src_out["type"] == link_type
        assert dst_in["type"] == link_type
        assert dst_in["link"] == link_id
