"""RelayVSR upscale tools: native graph wiring, tool contract, and manifest."""
import json
import unittest
from pathlib import Path

from stp_server.discovery import _convert_ui_to_api, _extract_stimma_nodes, DiscoveredWorkflow
from stp_server.tool_builder import _build_single_tool

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = {
    "2x": ("relayvsr_x2_lightx2v_int8_convrot.safetensors", "relayvsr_flash_vae_x2_fp32.safetensors"),
    "4x": ("relayvsr_x4_int8_convrot.safetensors", "relayvsr_flash_vae_x4_fp32.safetensors"),
}


class RelayVSRTests(unittest.TestCase):
    def setUp(self):
        self.info = json.loads((ROOT / "tests/fixtures/relayvsr_object_info.json").read_text())
        self.manifest = json.loads((ROOT / "models.json").read_text())["models"]

    def test_each_scale_is_a_one_step_upscale_with_its_own_weight_pair(self):
        for scale, (unet, vae) in WEIGHTS.items():
            with self.subTest(scale=scale):
                name = f"Stimma-RelayVSR-{scale}.json"
                api = _convert_ui_to_api(json.loads((ROOT / "workflows" / name).read_text()), self.info)
                by_type = {n["class_type"]: (k, n["inputs"]) for k, n in api.items()}
                video_id = by_type["StimmaVideoParam"][0]
                self.assertEqual(by_type["UNETLoader"][1]["unet_name"], unet)
                self.assertEqual(by_type["VAELoader"][1]["vae_name"], vae)
                self.assertEqual(by_type["RelayVSRConditioning"][1]["images"], [video_id, 0])
                sampler = by_type["KSampler"][1]
                self.assertEqual((sampler["steps"], sampler["cfg"]), (1, 1.0))
                decode = by_type["VSRDecode"][1]
                # The decoder must read the same low-quality frames as the conditioning.
                self.assertEqual(decode["images"], [video_id, 0])
                out = by_type["StimmaVideoOutput"][1]
                self.assertEqual(out["fps"], [video_id, 1])
                self.assertEqual(out["audio"], [video_id, 2])

                discovered = DiscoveredWorkflow(file_path=name, api_prompt=api, **_extract_stimma_nodes(api))
                tool = _build_single_tool(discovered, object_info=self.info, config=object(), provider=object()).to_descriptor()
                self.assertEqual(tool.id, f"relayvsr-video-upscale-{scale}")
                self.assertEqual(tool.task_types, ["upscale-video"])
                props = tool.parameter_schema["properties"]
                self.assertEqual(tool.parameter_schema["required"], ["input_videos"])
                self.assertEqual(props["input_videos"]["x-max-items"], 1)
                self.assertEqual((props["detail"]["minimum"], props["detail"]["maximum"]), (0.0, 1.0))
                self.assertTrue(tool.metadata["instructions"])

                for filename in (unet, vae):
                    entry = self.manifest[filename]
                    self.assertEqual(entry["source"]["repo"], "Comfy-Org/RelayVSR")
                    self.assertEqual(entry["used_by"], [name])


if __name__ == "__main__":
    unittest.main()
