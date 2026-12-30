"""Validation tests for the bundled ComfyUI example workflow JSON files."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from comfyui_gmicloud.nodes_v1 import NODE_CLASS_MAPPINGS

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKFLOW_FILES = sorted((REPO_ROOT / "workflows").glob("*.json"))

BUILTIN_COMFY_SINKS: dict[str, dict[str, str]] = {
    "SaveImage": {"images": "IMAGE"},
    "SaveVideo": {"video": "VIDEO"},
    "SaveAudio": {"audio": "AUDIO"},
}


def test_expected_three_workflows_exist() -> None:
    names = [p.name for p in WORKFLOW_FILES]
    assert names == [
        "01_prompt_to_image.json",
        "02_image_to_video.json",
        "03_narrated_storyboard.json",
    ]


@pytest.mark.parametrize("workflow_path", WORKFLOW_FILES, ids=lambda p: p.name)
def test_workflow_schema_links_and_secret_hygiene(workflow_path: Path) -> None:
    raw = json.loads(workflow_path.read_text(encoding="utf-8"))
    nodes: list[dict[str, Any]] = raw["nodes"]
    links: list[list[Any]] = raw["links"]

    node_by_id = {n["id"]: n for n in nodes}
    assert len(node_by_id) == len(nodes)

    for node in nodes:
        node_type = node["type"]
        if node_type in NODE_CLASS_MAPPINGS:
            cls = NODE_CLASS_MAPPINGS[node_type]
            # Verify output slot names match RETURN_NAMES
            out_names = [o["name"] for o in node["outputs"]]
            assert out_names == list(cls.RETURN_NAMES)

            # Verify GMICloudCredentials never ships with an embedded API key
            if node_type == "GMICloudCredentials":
                widgets = node["widgets_values"]
                assert widgets[0] == "GMI_API_KEY"
                assert widgets[1] == ""
        else:
            assert node_type in BUILTIN_COMFY_SINKS, f"Unknown node type: {node_type}"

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
