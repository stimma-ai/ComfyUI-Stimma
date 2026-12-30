"""Structural tests for the bundled Krea 2 Identity Edit and General Edit tools."""

import fnmatch
import importlib.util
import json
import sys
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

config_mod = types.ModuleType("stp_server.config")
config_mod.Config = type("Config", (), {})
sys.modules.setdefault("stp_server.config", config_mod)

from stp_server.discovery import (
    DiscoveredWorkflow,
    _convert_ui_to_api,
    _extract_stimma_nodes,
    _resolve_stimma_links,
    _validate_workflow,
)
from stp_server.executor import _strip_unprovided_input_chains
from stp_server.manage.resolve import resolve_source
from stp_server.tool_builder import _build_single_tool

_spec = importlib.util.spec_from_file_location("resolution", ROOT / "nodes" / "resolution.py")
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)
StimmaLimitResolution = _module.StimmaLimitResolution

IDENTITY = "Stimma-Krea2-Identity-Edit.json"
GENERAL = "Stimma-Krea2-General-Edit.json"
OBJECT_INFO = json.loads((ROOT / "tests/fixtures/krea2_edit_object_info.json").read_text())


def load(name):
    workflow = json.loads((ROOT / "workflows" / name).read_text())
    api = _convert_ui_to_api(workflow, OBJECT_INFO)
    issues = []
    warnings = _validate_workflow(api, OBJECT_INFO, issues)
    found = DiscoveredWorkflow(file_path=name, api_prompt=api, **_extract_stimma_nodes(api))
    assert not warnings, warnings
    return workflow, api, found


def descriptor(name):
    found = load(name)[2]
    return _build_single_tool(found, object_info=OBJECT_INFO, config=object(), provider=object()).to_descriptor()


def of_type(api, class_type):
    return {nid: node["inputs"] for nid, node in api.items() if node["class_type"] == class_type}


class SharedContractTests(unittest.TestCase):
    def test_links_are_consistent(self):
        for name in (IDENTITY, GENERAL):
            workflow = load(name)[0]
            nodes = {n["id"]: n for n in workflow["nodes"]}
            for link_id, src, slot, dst, target, _ in workflow["links"]:
                self.assertIn(link_id, nodes[src]["outputs"][slot]["links"])
                self.assertEqual(nodes[dst]["inputs"][target]["link"], link_id)

    def test_edit_lora_is_fixed_and_hidden_from_the_picker(self):
        for name, lora in ((IDENTITY, "krea2_identity_edit_v2"), (GENERAL, "krea2_general_edit_v2")):
            with self.subTest(name):
                api = load(name)[1]
                (built_in_id, built_in), = of_type(api, "LoraLoaderModelOnly").items()
                self.assertEqual(built_in["lora_name"], f"krea2-system/{lora}.safetensors")
                self.assertEqual(built_in["strength_model"], 1.0)
                (picker_id, picker), = of_type(api, "StimmaLoraLoader").items()
                self.assertEqual(picker["path_filter"], "krea2/**")
                self.assertFalse(fnmatch.fnmatch(built_in["lora_name"], picker["path_filter"]))
                # Both LoRAs reach the model before the reference patch.
                self.assertEqual(picker["model"], [built_in_id, 0])
                for patch in of_type(api, "Krea2EditModelPatch").values():
                    self.assertEqual(patch["model"], [picker_id, 0])

    def test_reference_is_encoded_for_the_latent_being_sampled(self):
        for name in (IDENTITY, GENERAL):
            api = load(name)[1]
            for patch in of_type(api, "Krea2EditModelPatch").values():
                self.assertEqual(patch["fit_mode"], "fit")
                self.assertIn("vae", patch)
                self.assertEqual(api[patch["source_image"][0]]["class_type"], "StimmaImageParam")
                for sampler in of_type(api, "KSampler").values():
                    self.assertEqual(patch["target_latent"], sampler["latent_image"])
            for encode in of_type(api, "Krea2EditGroundedEncode").values():
                self.assertEqual(encode["grounding_px"], 768)

    def test_models_are_in_the_manifest_with_their_license(self):
        manifest = json.loads((ROOT / "models.json").read_text())["models"]
        for name in (IDENTITY, GENERAL):
            api = load(name)[1]
            for field in ("unet_name", "clip_name", "vae_name", "lora_name"):
                for node in api.values():
                    model = node["inputs"].get(field)
                    if model is None:
                        continue
                    self.assertIn(name, manifest[model]["used_by"])
                    self.assertTrue(resolve_source(model)["url"].startswith("https://huggingface.co/"))
                    if field == "lora_name":
                        self.assertIn("non-commercial", manifest[model]["note"])
            self.assertIn("non-commercial", load(name)[2].tool_info["description"])


class IdentityEditTests(unittest.TestCase):
    def test_tool_contract(self):
        tool = descriptor(IDENTITY)
        props = tool.parameter_schema["properties"]
        self.assertEqual(tool.id, "krea2-identity-edit")
        self.assertEqual(props["input_images"]["x-min-items"], 1)
        self.assertEqual(props["input_images"]["x-max-items"], 2)
        self.assertEqual(props["reference_strength"]["default"], 2.0)
        self.assertEqual(props["steps"]["default"], 8)
        self.assertIs(props["keep_photo_framing"]["default"], False)
        self.assertIn("Krea 2 General Edit", tool.metadata["instructions"])

    def test_placement_choice(self):
        api = load(IDENTITY)[1]
        (switch,) = of_type(api, "ComfySwitchNode").values()
        self.assertTrue(api[switch["on_false"][0]]["inputs"]["ref_position"].startswith("beside"))
        self.assertTrue(api[switch["on_true"][0]]["inputs"]["ref_position"].startswith("aligned"))
        for patch in of_type(api, "Krea2EditModelPatch").values():
            # With two images the scene stays pinned at the author's strength.
            self.assertTrue(patch["ref_position_a"].startswith("aligned"))
            self.assertEqual(patch["ref_boost_a"], 1.0)

    def test_second_image_is_optional(self):
        api = load(IDENTITY)[1]
        person = next(nid for nid, node in of_type(api, "StimmaImageParam").items() if not node["required"])
        _strip_unprovided_input_chains(api, [person], OBJECT_INFO)
        self.assertEqual(len(of_type(api, "Krea2EditModelPatch")), 2)
        for node in (*of_type(api, "Krea2EditModelPatch").values(), *of_type(api, "Krea2EditGroundedEncode").values()):
            self.assertNotIn("source_image_b", node)
            self.assertNotIn("image_b", node)
        self.assertTrue(of_type(api, "StimmaImageOutput"))


class GeneralEditTests(unittest.TestCase):
    def test_tool_contract(self):
        tool = descriptor(GENERAL)
        props = tool.parameter_schema["properties"]
        self.assertEqual(tool.id, "krea2-general-edit")
        self.assertEqual(props["input_images"]["x-min-items"], 1)
        self.assertEqual(props["input_images"]["x-max-items"], 2)
        self.assertEqual(props["reference_strength"]["default"], 4.0)
        self.assertNotIn("output_megapixels", props)
        self.assertEqual((props["width"]["maximum"], props["height"]["maximum"]), (2048, 2048))
        self.assertIn("Krea 2 Identity Edit", tool.metadata["instructions"])

    def test_one_image_keeps_its_layout_and_a_second_sits_beside_it(self):
        api = load(GENERAL)[1]
        (choice,) = of_type(api, "StimmaImageModeModel").values()
        one, two = (api[choice[name][0]]["inputs"] for name in ("without_image", "with_image"))
        self.assertTrue(one["ref_position"].startswith("aligned"))
        self.assertNotIn("source_image_b", one)
        self.assertTrue(two["ref_position_a"].startswith("aligned"))
        self.assertTrue(two["ref_position"].startswith("beside"))
        self.assertEqual(one["ref_boost"], two["ref_boost_a"])
        for key in ("model", "source_image", "target_latent"):
            self.assertEqual(one[key], two[key])

        reference = next(nid for nid, node in of_type(api, "StimmaImageParam").items() if not node["required"])
        self.assertEqual((two["source_image_b"], choice["image"]), ([reference, 0], [reference, 0]))
        _strip_unprovided_input_chains(api, [reference], OBJECT_INFO)
        (choice,) = of_type(api, "StimmaImageModeModel").values()
        self.assertNotIn("image", choice)
        self.assertNotIn("image_b", next(iter(of_type(api, "Krea2EditGroundedEncode").values())))
        self.assertTrue(of_type(api, "StimmaImageOutput"))

    def test_runs_on_turbo_alone(self):
        api = load(GENERAL)[1]
        self.assertEqual(
            [n["unet_name"] for n in of_type(api, "UNETLoader").values()], ["krea2_turbo_fp8_scaled.safetensors"]
        )
        _resolve_stimma_links(api)
        (sampler,) = of_type(api, "KSampler").values()
        self.assertEqual((sampler["steps"], sampler["cfg"]), (8, 1.0))


class LimitResolutionTests(unittest.TestCase):
    def test_both_tools_use_the_requested_size_up_to_two_megapixels(self):
        for name in (IDENTITY, GENERAL):
            with self.subTest(name):
                api = load(name)[1]
                (param,) = of_type(api, "StimmaResolutionParam").values()
                param["width"], param["height"] = 2048, 1536
                _resolve_stimma_links(api)
                (latent,) = of_type(api, "EmptySD3LatentImage").values()
                (limit_id, limit), = of_type(api, "StimmaLimitResolution").items()
                self.assertEqual((latent["width"], latent["height"]), ([limit_id, 0], [limit_id, 1]))
                self.assertEqual(StimmaLimitResolution().execute(**limit), (1680, 1248))

    def test_keeps_shape_and_never_exceeds_the_limit(self):
        limit = StimmaLimitResolution().execute
        self.assertEqual(limit(1360, 768, 2097152, 16), (1360, 768))
        for width in range(512, 2049, 16):
            for height in range(512, 2049, 16):
                w, h = limit(width, height, 2097152, 16)
                self.assertLessEqual(w * h, 2097152)
                self.assertEqual((w % 16, h % 16), (0, 0))
                self.assertLess(abs((w / h) / (width / height) - 1), 0.025)


if __name__ == "__main__":
    unittest.main()
