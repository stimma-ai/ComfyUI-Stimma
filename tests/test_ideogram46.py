"""Ideogram 4.6: reference geometry, snapback sizing, and the bundled generate-and-edit workflow."""

import importlib.util
import json
from pathlib import Path
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = "Stimma-Ideogram4.6.json"

spec = importlib.util.spec_from_file_location("ideogram46", ROOT / "nodes" / "ideogram46.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def load():
    return json.loads((ROOT / "workflows" / WORKFLOW).read_text())


def edges(workflow):
    return {tuple(link[1:5]) for link in workflow["links"]}


def tokens(sizes):
    return sum((w // 32) * (h // 32) for w, h in sizes)


class ReferenceGeometryTests(unittest.TestCase):
    def test_reference_keeps_its_size_on_the_token_grid(self):
        self.assertEqual(module.reference_sizes([(1000, 750)]), [(992, 736)])
        self.assertEqual(module.reference_sizes([(1024, 1024)]), [(1024, 1024)])

    def test_references_share_the_token_budget(self):
        sizes = module.reference_sizes([(4096, 4096), (2048, 2048), (1024, 1024)])
        self.assertLessEqual(tokens(sizes), module.MAX_REFERENCE_TOKENS)
        self.assertTrue(all(w % 32 == 0 and h % 32 == 0 for w, h in sizes))
        # Scaled down together, so the first stays the largest.
        self.assertGreater(sizes[0][0], sizes[1][0])

    def test_sizes_stay_inside_the_model_limits(self):
        (w, h), = module.reference_sizes([(100, 80)])
        self.assertGreaterEqual(min(w, h), 256)
        (w, h), = module.reference_sizes([(9000, 9000)])
        self.assertLessEqual(w * h, 4096 * 4096)

    def test_long_references_are_cropped_to_six_to_one(self):
        (prepared,) = module.prepare_references([torch.rand(1, 256, 2048, 3)])
        self.assertLessEqual(prepared.shape[2] / prepared.shape[1], 6)

    def test_grid_flooring_keeps_six_to_one(self):
        (w, h), = module.reference_sizes([(1800, 300)])
        self.assertLessEqual(w / h, 6)
        w, h = module.fit_size(2048, 256, module.CANVAS_GRID)
        self.assertLessEqual(w / h, 6)
        self.assertEqual(h, 256)

    def test_edit_canvas_is_the_first_image_on_the_grid(self):
        self.assertEqual(module.edit_canvas(1000, 667), (992, 640))
        self.assertEqual(module.edit_canvas(1536, 1024), (1536, 1024))


class SnapbackTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.reference = torch.rand(1, 667, 1000, 3)

    def test_grid_render_returns_at_the_reference_size(self):
        edited = torch.rand(1, 640, 992, 3)
        out = module.snap_back(edited, self.reference, 15.0, 8.0, 60.0, True, enabled=False)
        self.assertEqual(tuple(out.shape), (1, 667, 1000, 3))

    def test_edit_at_resolution_keeps_the_requested_size(self):
        # 992x640 is also the grid size of the 1000x667 reference; a reframe must not be resized back.
        edited = torch.rand(1, 640, 992, 3)
        node = module.StimmaIdeogram46Snapback()
        out = node.execute(edited, False, edit_at_resolution=True, reference=self.reference)[0]
        self.assertIs(out, edited)

    def test_references_only_skips_restoration_even_at_the_same_size(self):
        shot = torch.zeros_like(self.reference)
        node = module.StimmaIdeogram46Snapback()
        self.assertIs(node.execute(shot, reference=self.reference, references_only=True)[0], shot)

    def test_references_cropped_to_six_to_one_pass_through(self):
        banner = torch.rand(1, 256, 2048, 3)
        edited = torch.rand(1, 256, 1536, 3)
        self.assertIs(module.snap_back(edited, banner, 15.0, 8.0, 60.0, True), edited)

    def test_other_sizes_and_generations_pass_through(self):
        node = module.StimmaIdeogram46Snapback()
        other = torch.rand(1, 1024, 1024, 3)
        self.assertIs(node.execute(other, True, reference=self.reference)[0], other)
        self.assertIs(node.execute(other, True)[0], other)


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.workflow = load()
        self.nodes = {n["id"]: n for n in self.workflow["nodes"]}

    def by_type(self, t):
        return [n for n in self.nodes.values() if n["type"] == t]

    def test_tool_identity(self):
        info = self.by_type("StimmaToolInfo")[0]["widgets_values"]
        self.assertEqual(info[0], "ideogram-4.6")
        self.assertEqual(info[2], "text-to-image,image-to-image")
        self.assertEqual(info[5:7], ["ideogram", "ideogram-v4.6"])
        self.assertEqual(self.by_type("CLIPLoader")[0]["widgets_values"][1], "ideogram4")

    def test_ideogram_preset_sampling_without_guidance(self):
        params = {n["widgets_values"][0]: n for n in self.nodes.values()
                  if n["type"] in ("StimmaIntParam", "StimmaFloatParam")}
        self.assertEqual(params["steps"]["widgets_values"][1], 12)
        self.assertEqual(params["schedule_shift"]["widgets_values"][1], 1.25)
        self.assertEqual(params["schedule_spread"]["widgets_values"][1], 2.25)
        self.assertEqual(params["resolution_shift"]["widgets_values"][1], 0.25)
        self.assertEqual(len(self.by_type("BasicGuider")), 1)
        self.assertFalse(self.by_type("CFGGuider"))
        scheduler = self.by_type("Ideogram4Scheduler")[0]["id"]
        refs = self.by_type("StimmaIdeogram46References")[0]["id"]
        # The schedule follows the canvas actually rendered (an edit's size, not the width/height params).
        self.assertIn((refs, 2, scheduler, 1), edges(self.workflow))
        self.assertIn((refs, 3, scheduler, 2), edges(self.workflow))

    def test_prompt_is_sent_as_written(self):
        self.assertFalse(self.by_type("Ideogram46MagicPrompt"))
        self.assertFalse(any("magic_prompt" in str(n.get("properties", {}).get("models", ""))
                             for n in self.nodes.values()))

    def test_edit_chain(self):
        refs = self.by_type("StimmaIdeogram46References")[0]
        images = [i["name"] for i in refs["inputs"] if i["name"].startswith("image_")]
        self.assertEqual(images, [f"image_{i}" for i in range(1, 11)])
        snap = self.by_type("StimmaIdeogram46Snapback")[0]
        first = next(n for n in self.by_type("StimmaImageParam") if n["widgets_values"][4] == 1)
        out = self.by_type("StimmaImageOutput")[0]
        slot = {i["name"]: n for n, i in enumerate(snap["inputs"])}
        self.assertIn((first["id"], 0, snap["id"], slot["reference"]), edges(self.workflow))
        # Reframes skip the resize back, so the snapback hears edit_at_resolution too.
        toggle = next(n for n in self.by_type("StimmaBoolParam") if n["widgets_values"][0] == "edit_at_resolution")
        self.assertIn((toggle["id"], 0, snap["id"], slot["edit_at_resolution"]), edges(self.workflow))
        self.assertIn((snap["id"], 0, out["id"], 0), edges(self.workflow))

    def test_references_only_controls_canvas_and_snapback(self):
        toggle = next(n for n in self.by_type("StimmaBoolParam") if n["widgets_values"][0] == "references_only")
        self.assertIs(toggle["widgets_values"][1], False)
        for kind in ("StimmaIdeogram46References", "StimmaIdeogram46Snapback"):
            node = self.by_type(kind)[0]
            slot = next(i for i, port in enumerate(node["inputs"]) if port["name"] == "references_only")
            self.assertIn((toggle["id"], 0, node["id"], slot), edges(self.workflow))

    def test_links_agree_with_sockets(self):
        for lid, src, slot, dst, inp, _ in self.workflow["links"]:
            self.assertIn(lid, self.nodes[src]["outputs"][slot]["links"])
            self.assertEqual(self.nodes[dst]["inputs"][inp]["link"], lid)

    def test_required_models_are_downloadable(self):
        manifest = json.loads((ROOT / "models.json").read_text())["models"]
        names = []
        for node in self.nodes.values():
            for model in node.get("properties", {}).get("models", []):
                entry = manifest[model["name"]]
                names.append(model["name"])
                self.assertIn(WORKFLOW, entry["used_by"])
                self.assertEqual(entry["directory"], model["directory"])
                self.assertEqual(len(entry["sha256"]), 64)
                self.assertIn(entry["source"]["path"], model["url"])
        self.assertEqual(len(names), 3)


if __name__ == "__main__":
    unittest.main()
