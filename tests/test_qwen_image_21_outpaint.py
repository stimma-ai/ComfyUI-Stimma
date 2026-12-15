"""Qwen Image 2.1 Outpaint must advertise Expand and keep its marked-canvas graph intact."""
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tests'))
from test_inpaint_workflows import object_info as inpaint_object_info
from stp_server.discovery import DiscoveredWorkflow, _convert_ui_to_api, _extract_stimma_nodes
from stp_server.tool_builder import _build_single_tool

NAME = 'Stimma-Qwen-Image-2.1-Outpaint.json'


def object_info():
    info = inpaint_object_info()
    info.update(json.loads((ROOT / 'tests/fixtures/minimax_h3_image_stimma_inputs.json').read_text()))
    return info


class QwenImage21OutpaintTests(unittest.TestCase):
    def setUp(self):
        self.workflow = json.loads((ROOT / 'workflows' / NAME).read_text())
        self.api = _convert_ui_to_api(self.workflow, object_info())

    def test_advertises_outpaint_contract(self):
        discovered = DiscoveredWorkflow(file_path=NAME, api_prompt=self.api, **_extract_stimma_nodes(self.api))
        tool = _build_single_tool(discovered, object_info=object_info(), config=object(), provider=object()).to_descriptor()
        self.assertEqual(tool.id, 'qwen-image-2.1-outpaint')
        self.assertEqual(tool.task_types, ['outpaint-image'])
        self.assertEqual(discovered.tool_info['model'], 'qwen-image-2.1')
        props = tool.parameter_schema['properties']
        self.assertIn('input_images', tool.parameter_schema['required'])
        self.assertEqual(props['input_images']['x-max-items'], 1)
        for edge in ('top', 'bottom', 'left', 'right'):
            self.assertEqual(props[f'expand_{edge}_pct']['default'], 0)
        self.assertNotIn('prompt', props)
        self.assertEqual(props['steps']['default'], 25)
        self.assertEqual(props['cfg']['default'], 1.0)

    def test_marked_canvas_and_original_reference(self):
        api = self.api
        enc = api['70']
        self.assertEqual(enc['class_type'], 'TextEncodeQwenImage21')
        # Image 1 is the marked, pre-scaled canvas; image 2 is the untouched source.
        self.assertEqual(enc['inputs']['images.image_1'], ['80', 0])
        self.assertEqual(enc['inputs']['images.image_2'], ['309', 0])
        # The source reference is capped near 1 MP; the full-res source still feeds the pad/composite.
        self.assertEqual(api['309']['inputs']['image'], ['20', 0])
        self.assertEqual(api['309']['inputs']['megapixels'], 1.0)
        # Resolution 0 keeps image 1 at the pre-scaled size the noise-masked latent was encoded at.
        self.assertEqual(enc['inputs']['resolution'], 0)
        self.assertEqual(api['83']['inputs']['width'], ['81', 0])
        self.assertEqual(api['81']['inputs']['image'], ['80', 0])
        self.assertEqual(api['24']['inputs']['color'], '255, 0, 255')
        self.assertIn('magenta', enc['inputs']['prompt'])
        sampler = api['60']['inputs']
        self.assertEqual(sampler['positive'], ['70', 0])
        self.assertEqual(sampler['negative'], ['70', 1])
        self.assertEqual(sampler['latent_image'], ['85', 0])
        self.assertEqual(enc['inputs']['negative_prompt'], ['304', 0])
        # RGBA decode is split before resizing, color matching and compositing.
        self.assertEqual(api['308']['inputs']['image'], ['38', 0])
        self.assertEqual(api['40']['inputs']['image'], ['308', 0])
        self.assertEqual(api['42']['inputs']['destination'], ['22', 0])
        self.assertEqual(api['42']['inputs']['mask'], ['23', 1])
        self.assertEqual(api['43']['inputs']['images'], ['42', 0])
        self.assertFalse(any(n['class_type'] == 'MiniMaxH3ImageConditioning' for n in api.values()))

    def test_manifest_and_link_integrity(self):
        manifest = json.loads((ROOT / 'models.json').read_text())['models']
        nodes = {n['id']: n for n in self.workflow['nodes']}
        for lid, src, slot, dst, inp, _ in self.workflow['links']:
            self.assertIn(lid, nodes[src]['outputs'][slot]['links'])
            self.assertEqual(nodes[dst]['inputs'][inp]['link'], lid)
        names = []
        for n in nodes.values():
            for model in n.get('properties', {}).get('models', []):
                names.append(model['name'])
                self.assertIn(NAME, manifest[model['name']]['used_by'])
        self.assertEqual(sorted(names), sorted([
            'qwen_image_2.1_int8_convrot.safetensors',
            'qwen3vl_8b_int8_convrot.safetensors',
            'qwen_image_2.1_vae_bf16.safetensors',
        ]))


if __name__ == '__main__':
    unittest.main()
