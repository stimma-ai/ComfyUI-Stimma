"""Discovery lists each models folder once per scan, not once per dropdown."""

import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from stp_server import discovery
from stp_server.config import Config

FILES = {"vae": ["a.safetensors"], "vae_copy": ["a.safetensors"], "loras": ["x.safetensors", "y.safetensors"]}


class TestFolderListings(unittest.TestCase):
    def setUp(self):
        self.calls = []

        def get_filename_list(name):
            self.calls.append(name)
            return list(FILES[name])

        fake = types.ModuleType("folder_paths")
        fake.folder_names_and_paths = dict.fromkeys(FILES)
        fake.get_filename_list = get_filename_list
        patcher = patch.dict(sys.modules, {"folder_paths": fake})
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_finds_the_first_folder_with_exactly_that_list(self):
        self.assertEqual(discovery._folder_for_combo(["a.safetensors"]), "vae")
        self.assertEqual(discovery._folder_for_combo(FILES["loras"]), "loras")
        self.assertIsNone(discovery._folder_for_combo(["x.safetensors"]))

    def scan(self, lora_list):
        prompt = {"0": {"class_type": "StimmaToolInfo", "inputs": {"slug": "t", "display_name": "T"}}}
        for i in range(1, 30):
            prompt[str(i)] = {"class_type": "SomeLoader", "inputs": {"file": f"missing-{i}.safetensors"}}
        info = {"StimmaToolInfo": {"input": {}}, "SomeLoader": {"input": {"required": {"file": [lora_list]}}}}
        with tempfile.TemporaryDirectory() as td:
            Path(td, "t.json").write_text(json.dumps(prompt))
            with patch.object(discovery, "_get_comfyui_workflow_dirs", return_value=[td]):
                found = discovery.discover_workflows(Config(), object_info=info)
        self.assertEqual(len(found[0].issues), 29)
        return {i["folder"] for i in found[0].issues}

    def test_a_scan_lists_each_folder_once_and_the_next_scan_looks_again(self):
        self.assertEqual(self.scan(FILES["loras"]), {"loras"})
        self.assertEqual(sorted(self.calls), sorted(FILES))
        with patch.dict(FILES, {"loras": ["z.safetensors"]}):
            self.assertEqual(self.scan(FILES["loras"]), {"loras"})


if __name__ == "__main__":
    unittest.main()
