"""Privacy tests for STP PNG metadata, startup receipt sweep, and asset deletion."""

import asyncio
import importlib
import json
import os
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import aiohttp
from aiohttp import web

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from stimma_tools_protocol.assets import LocalAssetServer
if "stp_server.config" in sys.modules and not hasattr(sys.modules["stp_server.config"], "load_config"):
    del sys.modules["stp_server.config"]
from stp_server.startup import _make_stp_cors_bypass_middleware, _sweep_stale_artifacts
from stp_server.transport import ComfyUITransport


def _load_outputs_module():
    package = types.ModuleType("privacy_test_nodes")
    package.__path__ = [str(REPO_ROOT / "nodes")]
    with patch.dict(sys.modules, {"privacy_test_nodes": package}):
        return importlib.import_module("privacy_test_nodes.outputs")


class _FakeTensor:
    """Minimal stand-in for a ComfyUI IMAGE tensor (H, W, C) in [0, 1]."""

    def __init__(self, array):
        self._array = array
        self.shape = array.shape

    def cpu(self):
        return self

    def numpy(self):
        return self._array


class TestImageOutputPrivacy(unittest.TestCase):
    def test_stp_mode_omits_prompt_and_extra_pnginfo_chunks(self):
        import numpy as np
        from PIL import Image

        outputs = _load_outputs_module()
        node = outputs.StimmaImageOutput()
        tensor = _FakeTensor(np.full((8, 8, 3), 0.5, dtype=np.float32))
        prompt = {"1": {"class_type": "CLIPTextEncode", "inputs": {"text": "private secret prompt"}}}
        extra_pnginfo = {"workflow": {"nodes": [{"id": 1}]}, "custom": {"note": "private"}}

        folder_paths = types.ModuleType("folder_paths")
        with patch.dict(sys.modules, {"folder_paths": folder_paths}), tempfile.TemporaryDirectory() as tmp:
            result = node.execute(
                [tensor],
                filename_prefix="Stimma",
                _stimma_output_dir=tmp,
                prompt=prompt,
                extra_pnginfo=extra_pnginfo,
            )
            saved = Path(tmp) / result["ui"]["images"][0]["filename"]
            self.assertTrue(saved.is_file())

            raw = saved.read_bytes()
            self.assertNotIn(b"private secret prompt", raw)
            self.assertNotIn(b"tEXt", raw)
            self.assertNotIn(b"iTXt", raw)
            self.assertNotIn(b"zTXt", raw)

            with Image.open(saved) as img:
                self.assertEqual(img.text, {})
                self.assertNotIn("prompt", img.info)
                self.assertNotIn("workflow", img.info)
                self.assertNotIn("custom", img.info)

    def test_standalone_mode_preserves_prompt_and_extra_pnginfo_chunks(self):
        import numpy as np
        from PIL import Image

        outputs = _load_outputs_module()
        node = outputs.StimmaImageOutput()
        tensor = _FakeTensor(np.full((8, 8, 3), 0.25, dtype=np.float32))
        prompt = {"1": {"class_type": "CLIPTextEncode", "inputs": {"text": "standalone prompt"}}}
        extra_pnginfo = {"workflow": {"nodes": [{"id": 1}]}}

        with tempfile.TemporaryDirectory() as tmp:
            folder_paths = types.ModuleType("folder_paths")
            folder_paths.get_output_directory = lambda: tmp
            folder_paths.get_save_image_path = lambda prefix, out_dir, w, h: (
                out_dir, prefix, 1, "", prefix
            )
            with patch.dict(sys.modules, {"folder_paths": folder_paths}):
                result = node.execute(
                    [tensor],
                    filename_prefix="Stimma",
                    _stimma_output_dir="",
                    prompt=prompt,
                    extra_pnginfo=extra_pnginfo,
                )

            saved = Path(tmp) / result["ui"]["images"][0]["filename"]
            self.assertTrue(saved.is_file())
            with Image.open(saved) as img:
                self.assertEqual(json.loads(img.text["prompt"]), prompt)
                self.assertEqual(json.loads(img.text["workflow"]), extra_pnginfo["workflow"])

    def test_video_and_audio_outputs_do_not_accept_prompt_metadata(self):
        outputs = _load_outputs_module()
        for cls in (outputs.StimmaVideoOutput, outputs.StimmaAudioOutput):
            hidden = cls.INPUT_TYPES().get("hidden", {})
            self.assertNotIn("prompt", hidden)
            self.assertNotIn("extra_pnginfo", hidden)


class TestStartupArtifactSweep(unittest.TestCase):
    def test_sweeps_expired_capture_receipts_and_removes_empty_dir(self):
        now = 2_000_000.0
        old_mtime = now - 25 * 3600

        with tempfile.TemporaryDirectory() as tmp:
            receipts_dir = Path(tmp) / "stimma-capture-receipts"
            receipts_dir.mkdir()
            expired_json = receipts_dir / "abc123.json"
            expired_tmp = receipts_dir / "def456.tmp"
            expired_json.write_text('{"output_dir": "/tmp/x"}')
            expired_tmp.write_text('{"partial": true}')
            os.utime(expired_json, (old_mtime, old_mtime))
            os.utime(expired_tmp, (old_mtime, old_mtime))

            with patch("stp_server.startup.tempfile.gettempdir", return_value=tmp):
                swept = _sweep_stale_artifacts(now=now)

            self.assertEqual(swept, 2)
            self.assertFalse(expired_json.exists())
            self.assertFalse(expired_tmp.exists())
            self.assertFalse(receipts_dir.exists())

    def test_preserves_fresh_capture_receipts_while_sweeping_expired_siblings(self):
        now = 2_000_000.0
        old_mtime = now - 25 * 3600
        fresh_mtime = now - 3600

        with tempfile.TemporaryDirectory() as tmp:
            receipts_dir = Path(tmp) / "stimma-capture-receipts"
            receipts_dir.mkdir()
            expired_json = receipts_dir / "expired.json"
            fresh_json = receipts_dir / "fresh.json"
            expired_json.write_text("{}")
            fresh_json.write_text("{}")
            os.utime(expired_json, (old_mtime, old_mtime))
            os.utime(fresh_json, (fresh_mtime, fresh_mtime))

            with patch("stp_server.startup.tempfile.gettempdir", return_value=tmp):
                swept = _sweep_stale_artifacts(now=now)

            self.assertEqual(swept, 1)
            self.assertFalse(expired_json.exists())
            self.assertTrue(fresh_json.exists())
            self.assertTrue(receipts_dir.is_dir())

    def test_stale_empty_receipts_dir_removed_but_fresh_empty_dir_kept(self):
        now = 2_000_000.0
        old_mtime = now - 25 * 3600
        fresh_mtime = now - 60

        with tempfile.TemporaryDirectory() as tmp:
            receipts_dir = Path(tmp) / "stimma-capture-receipts"
            receipts_dir.mkdir()
            os.utime(receipts_dir, (old_mtime, old_mtime))

            with patch("stp_server.startup.tempfile.gettempdir", return_value=tmp):
                _sweep_stale_artifacts(now=now)
            self.assertFalse(receipts_dir.exists())

            receipts_dir.mkdir()
            os.utime(receipts_dir, (fresh_mtime, fresh_mtime))
            with patch("stp_server.startup.tempfile.gettempdir", return_value=tmp):
                _sweep_stale_artifacts(now=now)
            self.assertTrue(receipts_dir.is_dir())

    def test_sweeps_input_and_tmp_artifacts_alongside_receipts(self):
        now = 2_000_000.0
        old_mtime = now - 25 * 3600

        with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as input_dir:
            stale_input = Path(input_dir) / "stimma_upload_old.png"
            stale_input.write_bytes(b"img")
            os.utime(stale_input, (old_mtime, old_mtime))

            stale_out = Path(tmp) / "stimma_output_old"
            stale_out.mkdir()
            (stale_out / "stimma_output_0000.png").write_bytes(b"out")
            os.utime(stale_out, (old_mtime, old_mtime))

            receipts_dir = Path(tmp) / "stimma-capture-receipts"
            receipts_dir.mkdir()
            stale_receipt = receipts_dir / "old.json"
            stale_receipt.write_text("{}")
            os.utime(stale_receipt, (old_mtime, old_mtime))

            folder_paths = types.ModuleType("folder_paths")
            folder_paths.get_input_directory = lambda: input_dir
            with (
                patch.dict(sys.modules, {"folder_paths": folder_paths}),
                patch("stp_server.startup.tempfile.gettempdir", return_value=tmp),
            ):
                swept = _sweep_stale_artifacts(now=now)

            self.assertEqual(swept, 3)
            self.assertFalse(stale_input.exists())
            self.assertFalse(stale_out.exists())
            self.assertFalse(receipts_dir.exists())


class TestLocalAssetServerDelete(unittest.IsolatedAsyncioTestCase):
    async def test_delete_endpoint_unlinks_file_is_idempotent_and_bypasses_origin_check(self):
        @web.middleware
        async def reject_cross_origin(request, handler):
            # Simulates ComfyUI's origin_only middleware rejecting non-local Origins.
            if request.headers.get("Origin"):
                return web.Response(status=403, text="Forbidden")
            return await handler(request)

        with tempfile.TemporaryDirectory() as tmp:
            asset_server = LocalAssetServer(tmp)
            app = web.Application(middlewares=[_make_stp_cors_bypass_middleware(), reject_cross_origin])
            transport = ComfyUITransport(app)
            transport.add_routes(asset_server.get_aiohttp_routes("/stp-v1/assets"))

            runner = web.AppRunner(app)
            await runner.setup()
            site = web.TCPSite(runner, "127.0.0.1", 0)
            await site.start()
            port = site._server.sockets[0].getsockname()[1]
            base = f"http://127.0.0.1:{port}"

            try:
                asset_id = await asset_server.upload(b"generated-png-bytes", ".png")
                asset_file = Path(tmp) / asset_id
                self.assertTrue(asset_file.is_file())

                headers = {"Origin": "tauri://localhost"}
                async with aiohttp.ClientSession() as session:
                    async with session.head(f"{base}/stp-v1/assets/{asset_id}", headers=headers) as resp:
                        self.assertEqual(resp.status, 200)

                    async with session.delete(f"{base}/stp-v1/assets/{asset_id}", headers=headers) as resp:
                        self.assertEqual(resp.status, 204)
                        self.assertEqual(resp.headers.get("Access-Control-Allow-Origin"), "*")

                    self.assertFalse(asset_file.exists())
                    self.assertFalse(await asset_server.exists(asset_id))

                    # Subsequent GET/HEAD/DELETE return 404 cleanly without errors.
                    async with session.head(f"{base}/stp-v1/assets/{asset_id}", headers=headers) as resp:
                        self.assertEqual(resp.status, 404)
                    async with session.get(f"{base}/stp-v1/assets/{asset_id}", headers=headers) as resp:
                        self.assertEqual(resp.status, 404)
                    async with session.delete(f"{base}/stp-v1/assets/{asset_id}", headers=headers) as resp:
                        self.assertEqual(resp.status, 404)

                    # Invalid / path-traversal asset IDs are rejected with 400 before touching disk.
                    outside = Path(tmp).parent / f"stimma_escape_{os.getpid()}.png"
                    outside.write_bytes(b"keep")
                    try:
                        async with session.delete(
                            f"{base}/stp-v1/assets/..%2F{outside.name}", headers=headers
                        ) as resp:
                            self.assertEqual(resp.status, 400)
                        self.assertTrue(outside.is_file())
                    finally:
                        outside.unlink(missing_ok=True)
            finally:
                await runner.cleanup()

    async def test_concurrent_delete_is_race_safe(self):
        with tempfile.TemporaryDirectory() as tmp:
            asset_server = LocalAssetServer(tmp)
            asset_id = await asset_server.upload(b"payload", ".png")
            results = await asyncio.gather(
                asset_server.delete(asset_id),
                asset_server.delete(asset_id),
            )
            self.assertCountEqual(results, [True, False])
            self.assertFalse(await asset_server.exists(asset_id))

    def test_routes_compatible_with_aiohttp_add_routes(self):
        with tempfile.TemporaryDirectory() as tmp:
            asset_server = LocalAssetServer(tmp)
            app = web.Application()
            app.add_routes(asset_server.get_aiohttp_routes("/stp-v1/assets"))


if __name__ == "__main__":
    unittest.main()
