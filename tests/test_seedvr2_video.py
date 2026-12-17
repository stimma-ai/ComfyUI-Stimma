"""SeedVR2 video upscale tools: the video input and long videos in parts."""
import json
import unittest
from pathlib import Path

from stp_server.discovery import _convert_ui_to_api, _extract_stimma_nodes, DiscoveredWorkflow
from stp_server.tool_builder import _build_single_tool

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = {"3B": "seedvr2-video-upscale-3b", "7B": "seedvr2-video-upscale-7b"}


class SeedVR2VideoTests(unittest.TestCase):
    def setUp(self):
        self.info = json.loads((ROOT / "tests/fixtures/seedvr2_video_object_info.json").read_text())

    def _api(self, size):
        name = f"Stimma-SeedVR2-Video-{size}.json"
        return name, _convert_ui_to_api(json.loads((ROOT / "workflows" / name).read_text()), self.info)

    def test_video_input_lines_up_with_the_node(self):
        for size, slug in WORKFLOWS.items():
            with self.subTest(size=size):
                name, api = self._api(size)
                video_id, video = next((k, n["inputs"]) for k, n in api.items() if n["class_type"] == "StimmaVideoParam")
                self.assertEqual((video["required"], video["ui_control"], video["ui_order"]), (True, "video_picker", 1))
                upscaler = next(n["inputs"] for n in api.values() if n["class_type"] == "SeedVR2VideoUpscaler")
                self.assertEqual(upscaler["image"], [video_id, 0])

                discovered = DiscoveredWorkflow(file_path=name, api_prompt=api, **_extract_stimma_nodes(api))
                tool = _build_single_tool(discovered, object_info=self.info, config=object(), provider=object()).to_descriptor()
                self.assertEqual(tool.id, slug)
                props = tool.parameter_schema["properties"]
                self.assertEqual(props["input_videos"]["x-control"], "video_picker")
                # Nothing about parts reaches the caller.
                self.assertEqual(sorted(props), ["color_correction", "input_videos", "resolution", "seed"])

    def test_long_videos_run_in_parts(self):
        # SeedVR2 takes any number of frames in batches of its own; a part is
        # bounded by the memory its output frames take.
        for size in WORKFLOWS:
            with self.subTest(size=size):
                _, api = self._api(size)
                video = next(n["inputs"] for n in api.values() if n["class_type"] == "StimmaVideoParam")
                self.assertEqual(
                    (video["part_frames"], video["part_step"], video["part_overlap"], video["max_fps"]),
                    (241, 1, 16, 0),
                )
                self.assertEqual(video["_stimma_part"], "")


if __name__ == "__main__":
    unittest.main()
