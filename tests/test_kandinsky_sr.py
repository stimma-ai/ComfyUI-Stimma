"""Kandinsky ImageSR 2.0 and Kandinsky 6 VSR tools: graph, tool contract, setup."""
import asyncio
import importlib.util
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from stp_server.discovery import (
    _DIFFUSERS_BUNDLES, _IMAGESR_HUB_ID, _convert_ui_to_api, _extract_stimma_nodes, _validate_workflow,
    DiscoveredWorkflow,
)
from stp_server.manage import nodes as nodepacks
from stp_server.tool_builder import _build_single_tool

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("kandinsky_params", ROOT / "nodes/params.py")
_params = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_params)
StimmaIntToChoice = _params.StimmaIntToChoice
IMAGE = "Stimma-Kandinsky-ImageSR-2.0.json"
VIDEO = "Stimma-Kandinsky6-VSR.json"


def _api(name, info):
    return _convert_ui_to_api(json.loads((ROOT / "workflows" / name).read_text()), info)


def _by_type(api):
    return {n["class_type"]: (k, n["inputs"]) for k, n in api.items()}


class KandinskySRTests(unittest.TestCase):
    def setUp(self):
        self.info = json.loads((ROOT / "tests/fixtures/kandinsky_sr_object_info.json").read_text())
        self.manifest = json.loads((ROOT / "models.json").read_text())["models"]

    def _tool(self, name):
        api = _api(name, self.info)
        discovered = DiscoveredWorkflow(file_path=name, api_prompt=api, **_extract_stimma_nodes(api))
        return api, _build_single_tool(discovered, object_info=self.info, config=object(), provider=object()).to_descriptor()

    def test_tools_offer_the_upscale_picker_at_two_and_four(self):
        for name, task, media in ((IMAGE, "upscale-image", "input_images"), (VIDEO, "upscale-video", "input_videos")):
            with self.subTest(name=name):
                _, tool = self._tool(name)
                self.assertEqual(tool.task_types, [task])
                self.assertEqual(tool.parameter_schema["required"], [media])
                scale = tool.parameter_schema["properties"]["scale_factor"]
                self.assertEqual((scale["x-control"], scale["minimum"], scale["maximum"], scale["x-step"]),
                                 ("upscale_resolution", 2, 4, 2))
                self.assertTrue(tool.metadata["instructions"])

    def test_scale_reaches_each_node_in_its_own_label(self):
        self.assertEqual(StimmaIntToChoice().execute(4, "x{}"), ("x4",))
        self.assertEqual(StimmaIntToChoice().execute(2, "{}x"), ("2x",))
        api, _ = self._tool(IMAGE)
        t = _by_type(api)
        choice_id, choice = t["StimmaIntToChoice"]
        self.assertEqual(choice["template"], "x{}")
        self.assertEqual(t["KandinskyImageSRUpscale"][1]["scale"], [choice_id, 0])
        self.assertEqual(t["LoadKandinskyImageSR"][1]["model"], _IMAGESR_HUB_ID)

        api, _ = self._tool(VIDEO)
        t = _by_type(api)
        choice_id, choice = t["StimmaIntToChoice"]
        self.assertEqual(choice["template"], "{}x")
        up = t["Kandinsky6VSRUpscale"][1]
        self.assertEqual(up["scale"], [choice_id, 0])
        self.assertEqual(t["Kandinsky6LatentUpscalerLoader"][1]["target_scale"], [choice_id, 0])
        # The node resamples and trims, so the output takes its frame rate and audio, not the source's.
        out = t["StimmaVideoOutput"][1]
        convert_id = out["fps"][0]
        self.assertEqual(out["fps"], [convert_id, 1])
        self.assertEqual(api[convert_id]["inputs"]["value"], [t["Kandinsky6VSRUpscale"][0], 1])
        self.assertEqual(out["audio"], [t["Kandinsky6VSRUpscale"][0], 2])

    def test_a_long_video_is_run_in_parts_on_the_models_frame_grid(self):
        api, tool = self._tool(VIDEO)
        video = _by_type(api)["StimmaVideoParam"][1]
        # 361 frames is the model's budget and it takes 1 + 8k of them.
        self.assertEqual((video["part_frames"], video["part_step"], video["max_fps"]), (361, 8, 25))
        # Neighboring parts share frames, so the join fades instead of cutting.
        self.assertEqual(video["part_overlap"], 16)
        self.assertEqual((video["part_frames"] - 1) % video["part_step"], 0)
        self.assertEqual(video["_stimma_part"], "")
        # Nothing about parts reaches the caller: it is one video in, one out.
        self.assertEqual(sorted(tool.parameter_schema["properties"]), ["input_videos", "scale_factor"])
        self.assertIn("any length", tool.metadata["instructions"])
        self.assertNotIn("Split", tool.metadata["instructions"])

    def test_every_bundle_file_has_a_manifest_source(self):
        api = _api(VIDEO, self.info)
        loader_files = [inputs[key] for _, inputs in _by_type(api).values() for key in
                        ("unet_name", "kvae_checkpoint", "latent_upscaler_checkpoint") if key in inputs]
        for class_type, (bundle, files) in _DIFFUSERS_BUNDLES.items():
            for name in [f"{bundle}/{f}" for f in files] + (loader_files if "6" in class_type else []):
                with self.subTest(file=name):
                    entry = self.manifest[name]
                    self.assertEqual(entry["directory"], "diffusion_models")
                    self.assertTrue(entry["source"]["revision"])

    def test_missing_bundle_files_are_setup_dependencies_and_a_complete_one_runs_locally(self):
        with tempfile.TemporaryDirectory() as root:
            fake = types.SimpleNamespace(get_folder_paths=lambda folder: [root])
            with mock.patch.dict(sys.modules, {"folder_paths": fake}):
                api = _api(VIDEO, self.info)
                issues = []
                _validate_workflow(api, self.info, issues)
                names = {i["name"] for i in issues}
                bundle, files = _DIFFUSERS_BUNDLES["Kandinsky6VSRUpscale"]
                self.assertTrue({f"{bundle}/{f}" for f in files} <= names)
                self.assertIn(f"{bundle}/vae/diffusion_pytorch_model.safetensors", names)
                self.assertTrue(all(i["folder"] == "diffusion_models" for i in issues))

                api = _api(IMAGE, self.info)
                issues = []
                _validate_workflow(api, self.info, issues)
                bundle, files = _DIFFUSERS_BUNDLES["LoadKandinskyImageSR"]
                self.assertEqual({i["name"] for i in issues}, {f"{bundle}/{f}" for f in files})
                self.assertEqual(_by_type(api)["LoadKandinskyImageSR"][1]["model"], _IMAGESR_HUB_ID)

                for f in files:
                    path = Path(root, bundle, f)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text("{}")
                api = _api(IMAGE, self.info)
                issues = []
                _validate_workflow(api, self.info, issues)
                self.assertEqual(issues, [])
                self.assertEqual(_by_type(api)["LoadKandinskyImageSR"][1]["model"], str(Path(root, bundle)))

    def test_a_component_file_from_another_bundle_is_never_substituted(self):
        info = json.loads(json.dumps(self.info))
        other = "Some-Other-Diffusers/transformer/diffusion_pytorch_model.safetensors"
        info["UNETLoader"]["input"]["required"]["unet_name"][0] = [other]
        api = _api(VIDEO, info)
        issues = []
        _validate_workflow(api, info, issues)
        unet_id, unet = _by_type(api)["UNETLoader"]
        self.assertNotEqual(unet["unet_name"], other)
        self.assertIn(unet["unet_name"], {i["name"] for i in issues})

    def test_a_workflow_with_its_own_imagesr_bundle_needs_no_setup(self):
        with tempfile.TemporaryDirectory() as root:
            fake = types.SimpleNamespace(get_folder_paths=lambda folder: [root])
            with mock.patch.dict(sys.modules, {"folder_paths": fake}):
                api = _api(IMAGE, self.info)
                loader_id, loader = _by_type(api)["LoadKandinskyImageSR"]
                loader["model"] = "/models/my-imagesr"
                issues = []
                _validate_workflow(api, self.info, issues)
                self.assertEqual(issues, [])
                self.assertEqual(loader["model"], "/models/my-imagesr")

    def test_packs_install_by_registry_id(self):
        for class_type, pack_id in (("LoadKandinskyImageSR", "kandinsky-imagesr"), ("Kandinsky6VSRUpscale", "kandinsky6-sr")):
            loop = asyncio.new_event_loop()  # asyncio.run would clear the loop other tests share
            try:
                pack = loop.run_until_complete(nodepacks.lookup_pack(class_type))
            finally:
                loop.close()
            self.assertEqual(pack["url"], pack_id)
            self.assertEqual(nodepacks.manual_instructions(pack_id), f"comfy node registry-install {pack_id}")


if __name__ == "__main__":
    unittest.main()
