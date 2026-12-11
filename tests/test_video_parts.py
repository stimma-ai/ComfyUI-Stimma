"""Long videos run in parts: the plan, the frames each part reads, and the join."""
import asyncio
import json
import os
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
from unittest.mock import AsyncMock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

if "stp_server.config" not in sys.modules:
    config_mod = types.ModuleType("stp_server.config")
    config_mod.Config = type("Config", (), {})
    sys.modules["stp_server.config"] = config_mod

import stimma_video_parts as vp
from stp_server import executor

try:
    import cv2  # noqa: F401
    import numpy as np
    HAVE_VIDEO = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))
except ImportError:
    HAVE_VIDEO = False

W, H = 64, 48


def _await(coro):
    # asyncio.run would clear the loop other test modules share.
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


def _run(total, part_frames, part_step, tool=lambda count: count, overlap=0, cuts=None):
    """Walk a plan against a tool that returns ``tool(count)`` leading frames.

    Returns the frames written, in order, and the parts as planned. With an
    overlap, a part's first ``blend`` frames are faded with the part before, so
    they must be exactly the frames that part ended on. With ``cuts``, the
    parts come back whole, as ``(start, count, drop, blend, pad)``.
    """
    covered, position, parts = [], 0, []
    while True:
        planned = vp.next_part(position, total, part_frames, part_step, overlap, cuts or ())
        if planned is None:
            break
        start, count, drop, blend, pad = planned
        assert pad >= 0
        assert (part_frames - count - pad) % part_step == 0, "not a length the tool takes"
        returned = tool(count + pad)
        kept = min(returned, count)
        assert kept - drop - blend > 0
        assert start + drop + blend == position, "a part must begin where the one before ends"
        assert blend == 0 or position - blend >= (parts[-1][0] + parts[-1][2]), "fade reaches past the part before"
        assert not any(position - blend < c <= position for c in cuts or () if blend), "fade crosses a scene cut"
        covered.extend(range(start + drop + blend, start + kept))
        if cuts is not None:
            parts.append(planned)
        else:
            assert pad == 0
            parts.append((start, count, drop) if not overlap else (start, count, drop, blend))
        position = start + kept
        if returned < count + pad:
            part_frames = min(part_frames, returned)
        assert len(parts) < 10000
    return covered, parts


def _floor_grid(cap):
    return lambda count: 1 + ((min(count, cap) - 1) // 8) * 8


class PlanTests(unittest.TestCase):
    def test_six_minutes_is_full_parts_then_two_that_share_the_rest(self):
        covered, parts = _run(8688, 361, 8, _floor_grid(361))
        self.assertEqual(covered, list(range(8688)))
        self.assertEqual(len(parts), 25)
        self.assertEqual(parts[:23], [(i * 361, 361, 0) for i in range(23)])
        # 385 frames are left: two parts of 193, the last anchored to the end
        # and overlapping by one frame, rather than 361 and a 25-frame sliver.
        self.assertEqual(parts[23:], [(8303, 193, 0), (8495, 193, 1)])

    def test_no_part_of_a_long_clip_is_a_sliver(self):
        for total in range(362, 1500):
            _, parts = _run(total, 361, 8, _floor_grid(361))
            self.assertGreaterEqual(min(count for _, count, _ in parts), 177, total)

    def test_every_length_is_covered_exactly_once_and_in_order(self):
        for total in list(range(362, 1100)) + [8687, 8688, 8689]:
            covered, parts = _run(total, 361, 8, _floor_grid(361))
            self.assertEqual(covered, list(range(total)), total)
            for _, count, _ in parts:
                self.assertEqual((361 - count) % 8, 0, total)

    def test_a_tail_already_on_the_grid_needs_no_overlap(self):
        self.assertEqual(vp.next_part(361, 361 + 25, 361, 8), (361, 25, 0, 0, 0))

    def test_neighbors_share_frames_so_the_join_can_fade(self):
        covered, parts = _run(8688, 361, 8, _floor_grid(361), overlap=16)
        self.assertEqual(covered, list(range(8688)))
        self.assertEqual(parts[0], (0, 361, 0, 0))
        self.assertEqual(parts[1], (345, 361, 0, 16))
        self.assertEqual(parts[2], (690, 361, 0, 16))
        self.assertEqual(len(parts), 26)
        self.assertTrue(all(blend == 16 for _, _, _, blend in parts[1:]))
        self.assertEqual(parts[-1][0] + parts[-1][1], 8688)

    def test_overlapping_parts_cover_every_length_once_on_the_grid(self):
        for overlap in (8, 16, 24):
            for total in list(range(362, 1200)) + [8687, 8688, 8689]:
                covered, parts = _run(total, 361, 8, _floor_grid(361), overlap=overlap)
                self.assertEqual(covered, list(range(total)), (overlap, total))
                for _, count, _, _ in parts:
                    self.assertEqual((361 - count) % 8, 0, (overlap, total))
                self.assertGreaterEqual(min(count for _, count, _, _ in parts), 177, (overlap, total))

    def test_overlapping_parts_survive_a_tool_that_returns_less(self):
        covered, parts = _run(2000, 361, 8, _floor_grid(241), overlap=16)
        self.assertEqual(covered, list(range(2000)))
        self.assertEqual(parts[1][:2], (225, 241))

    def test_a_tool_that_returns_less_than_it_was_sent_still_covers_the_clip(self):
        # The node pack lowered its cap to 241 under a workflow that says 361.
        covered, parts = _run(2000, 361, 8, _floor_grid(241))
        self.assertEqual(covered, list(range(2000)))
        self.assertEqual(parts[0], (0, 361, 0))
        self.assertEqual(parts[1], (241, 241, 0))

    def test_any_length_is_accepted_when_there_is_no_step(self):
        covered, parts = _run(1000, 300, 1)
        self.assertEqual(covered, list(range(1000)))
        self.assertEqual(parts, [(0, 300, 0), (300, 300, 0), (600, 200, 0), (800, 200, 0)])

    def test_a_clip_shorter_than_any_accepted_length_is_filled_out(self):
        self.assertEqual(vp.next_part(0, 5, 361, 8), (0, 5, 0, 0, 4))
        self.assertEqual(vp.next_part(0, 3, 361, 8), (0, 3, 0, 0, 6))
        self.assertEqual(vp.next_part(0, 3, 16, 8), (0, 3, 0, 0, 5))
        self.assertIsNone(vp.next_part(10, 10, 361, 8))


class CutTests(unittest.TestCase):
    """Parts end on scene cuts, where a join cannot be seen."""

    def test_each_shot_is_a_part_and_nothing_is_faded(self):
        # A cut every three seconds: each shot is a part. None is an accepted
        # length, so each is filled out with one frame of its own shot rather
        # than one of the next. That goes for the 8 frames of the last shot
        # too: at the end of the part before, a model renders them worst.
        cuts = list(range(72, 800, 72))
        covered, parts = _run(800, 361, 8, overlap=16, cuts=cuts)
        self.assertEqual(covered, list(range(800)))
        self.assertEqual(parts, [(72 * i, 72, 0, 0, 1) for i in range(11)] + [(792, 8, 0, 0, 1)])

    def test_a_shot_that_fits_in_a_part_is_never_joined_inside(self):
        # Both shots fit, so the short last one must not push a join into the first.
        covered, parts = _run(370, 361, 8, overlap=16, cuts=[345])
        self.assertEqual(covered, list(range(370)))
        self.assertEqual(parts, [(0, 345, 0, 0, 0), (345, 25, 0, 0, 0)])

    def test_a_tool_with_one_accepted_length_still_covers_the_clip(self):
        covered, parts = _run(500, 361, 361, overlap=16, cuts=[360])
        self.assertEqual(covered, list(range(500)))
        self.assertEqual(parts, [(0, 360, 0, 0, 1), (360, 140, 0, 0, 221)])

    def test_a_short_first_shot_does_not_push_a_join_into_the_next(self):
        # 20 frames, then a shot that fits in a part whole.
        covered, parts = _run(370, 361, 8, overlap=16, cuts=[20])
        self.assertEqual(covered, list(range(370)))
        self.assertEqual(parts, [(0, 20, 0, 0, 5), (20, 350, 0, 0, 3)])

    def test_shots_too_short_to_be_a_part_share_one(self):
        cuts = [20, 40, 60, 200, 215, 400]
        covered, parts = _run(600, 361, 8, overlap=16, cuts=cuts)
        self.assertEqual(covered, list(range(600)))
        self.assertEqual([(start, count) for start, count, _, _, _ in parts], [(0, 60), (60, 140), (200, 200), (400, 200)])

    def test_a_shot_longer_than_a_part_is_joined_inside_with_a_fade(self):
        covered, parts = _run(1000, 361, 8, overlap=16, cuts=[500])
        self.assertEqual(covered, list(range(1000)))
        self.assertEqual(parts, [
            (0, 361, 0, 0, 0),
            # Ends on the cut; reaches further back into its own shot to make
            # an accepted length, and fades over 16 frames of it.
            (339, 161, 6, 16, 0),
            # Starts on the cut: nothing shared with the shot before.
            (500, 257, 0, 0, 0),
            (735, 265, 6, 16, 0),
        ])

    def test_a_join_inside_a_shot_keeps_clear_of_the_shots_end(self):
        # A full part would stop three frames short of the cut and leave the
        # next part three frames of this shot to start from.
        covered, parts = _run(1000, 361, 8, overlap=16, cuts=[364])
        self.assertEqual(covered, list(range(1000)))
        self.assertEqual(parts[:2], [(0, 313, 0, 0, 0), (291, 73, 6, 16, 0)])
        self.assertEqual(parts[2][0], 364)

    def test_a_short_last_shot_is_its_own_part(self):
        covered, parts = _run(800, 361, 8, overlap=16, cuts=[360, 760])
        self.assertEqual(covered, list(range(800)))
        self.assertEqual(parts, [(0, 360, 0, 0, 1), (360, 225, 0, 0, 0), (567, 193, 2, 16, 0), (760, 40, 0, 0, 1)])

    def test_any_cuts_still_cover_every_frame_once_on_the_grid(self):
        import random
        rng = random.Random(7)
        for _ in range(400):
            total = rng.randrange(362, 4000)
            cuts = sorted(rng.sample(range(1, total), rng.randrange(0, 1 + total // 40)))
            for overlap in (0, 16):
                covered, parts = _run(total, 361, 8, overlap=overlap, cuts=cuts)
                self.assertEqual(covered, list(range(total)), (total, cuts, overlap))
                # A part that had to be filled out is one that ends on a cut
                # or on the end of the clip.
                for start, count, _, _, pad in parts:
                    self.assertTrue(not pad or start + count in cuts + [total], (total, cuts, overlap))

    def test_cuts_survive_a_tool_that_returns_less(self):
        cuts = list(range(72, 2000, 72))
        covered, _ = _run(2000, 361, 8, _floor_grid(241), overlap=16, cuts=cuts)
        self.assertEqual(covered, list(range(2000)))

    def test_a_cut_is_a_sharp_change_that_stands_out_from_its_neighbors(self):
        quiet = [0.0, 1, 1, 2, 1, 1, 2, 1, 1, 1]
        self.assertEqual(vp.cuts_from_scores(quiet), [])
        self.assertEqual(vp.cuts_from_scores(quiet[:5] + [40.0] + quiet[5:]), [5])
        # Fast motion: large changes on every frame, none of them a cut.
        self.assertEqual(vp.cuts_from_scores([0.0] + [20.0, 24.0, 19.0, 26.0] * 5), [])
        # A flash: out and back are both sharp.
        self.assertEqual(vp.cuts_from_scores(quiet[:4] + [50.0, 50.0] + quiet[4:]), [4, 5])

    def test_cuts_follow_the_clip_onto_a_slower_timeline(self):
        # 60 fps brought down to 25: timeline frame j is source frame round(2.4 j).
        self.assertEqual(vp.timeline_cuts([0, 12, 13, 599], 600, 60.0, 0, 25), [5, 6])
        self.assertEqual(vp.timeline_cuts([100], 600, 24.0, 0, 25), [100])


class TimelineTests(unittest.TestCase):
    def test_a_clip_at_or_under_the_ceiling_keeps_its_frames(self):
        for fps in (12.0, 23.976, 24.0, 25.0):
            self.assertEqual(vp.timeline_frames(1000, fps, 0, 25), 1000)
            self.assertEqual(vp.source_indices(10, 4, 1000, fps, 0, 25), [10, 11, 12, 13])
        self.assertEqual(vp.timeline_fps(23.976, 0, 25), 24)

    def test_a_faster_clip_is_brought_down_on_one_timeline_for_the_whole_clip(self):
        total = vp.timeline_frames(900, 30.0, 0, 25)
        self.assertEqual(total, 750)
        self.assertEqual(vp.timeline_fps(30.0, 0, 25), 25)
        whole = vp.source_indices(0, total, 900, 30.0, 0, 25)
        self.assertEqual(whole[:6], [0, 1, 2, 4, 5, 6])
        self.assertLessEqual(whole[-1], 899)
        # Cutting into parts picks the same source frames as taking it whole.
        pieces = []
        for start in range(0, total, 97):
            pieces += vp.source_indices(start, 97, 900, 30.0, 0, 25)
        self.assertEqual(pieces, whole)

    def test_a_forced_rate_matches_the_whole_clip_resample(self):
        total = vp.timeline_frames(300, 30.0, 24, 0)
        self.assertEqual(total, 240)
        whole = vp.source_indices(0, total, 300, 30.0, 24, 0)
        self.assertEqual((whole[0], whole[-1], len(whole)), (0, 299, 240))
        self.assertEqual(vp.timeline_frames(300, 24.0, 24, 0), 300)

    def test_only_a_fractional_source_rate_has_its_timestamps_restored(self):
        self.assertEqual(vp.restored_rate_scale(24.0, 0, 25), 1.0)
        self.assertEqual(vp.restored_rate_scale(30.0, 0, 25), 1.0)
        self.assertAlmostEqual(vp.restored_rate_scale(24000 / 1001, 0, 25), 1.001, places=6)

    def test_a_part_request_must_be_complete(self):
        self.assertIsNone(vp.parse_part(""))
        self.assertIsNone(vp.parse_part("{not json"))
        self.assertIsNone(vp.parse_part(json.dumps({"start": 0, "count": 9})))
        self.assertEqual(
            vp.parse_part(json.dumps({"start": 9, "count": 9, "source_frames": 40, "source_fps": 24})),
            {"start": 9, "count": 9, "source_frames": 40, "source_fps": 24.0, "pad": 0},
        )
        self.assertEqual(
            vp.parse_part(json.dumps({"start": 9, "count": 9, "pad": 3, "source_frames": 40, "source_fps": 24}))["pad"], 3)


# --- Real files --------------------------------------------------------------

LEVELS = 24


def _coded(index):
    """A frame that says which frame it is, in a way that survives encoding."""
    frame = np.zeros((H, W, 3), dtype=np.uint8)
    frame[:, : W // 2] = 20 + 9 * (index % LEVELS)
    frame[:, W // 2:] = 20 + 9 * ((index // LEVELS) % LEVELS)
    return frame


def _decode(frame):
    low = int(round((float(frame[12:, 4: W // 2 - 4].mean()) - 20) / 9))
    high = int(round((float(frame[12:, W // 2 + 4: W - 4].mean()) - 20) / 9))
    return high * LEVELS + low


def _write(path, frames, fps="24", audio=False):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cmd = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{W}x{H}", "-r", str(fps), "-i", "pipe:0"]
    if audio:
        cmd += ["-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100", "-shortest", "-c:a", "aac"]
    cmd += ["-c:v", "libx264", "-preset", "ultrafast", "-crf", "12", "-pix_fmt", "yuv420p", path]
    subprocess.run(cmd, input=np.stack(frames).tobytes(), check=True)


def _read_all(path):
    frames, _ = vp.probe_source(path)
    return [_decode(f) for f in vp.read_frames(path, list(range(frames)))]


@unittest.skipUnless(HAVE_VIDEO, "needs OpenCV and ffmpeg")
class FileTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="stimma_parts_test_")
        self.addCleanup(shutil.rmtree, self.dir, True)

    def test_a_part_reads_exactly_its_own_frames(self):
        src = os.path.join(self.dir, "src.mp4")
        _write(src, [_coded(i) for i in range(120)])
        self.assertEqual(vp.probe_source(src), (120, 24.0))
        got = vp.read_frames(src, [50, 51, 51, 60, 119])
        self.assertEqual([_decode(f) for f in got], [50, 51, 51, 60, 119])
        with self.assertRaises(RuntimeError):
            vp.read_frames(src, [119, 120])

    def test_cuts_are_found_where_the_picture_changes_at_once(self):
        # Each shot drifts slowly; the next one starts somewhere else entirely.
        def shot(base, length):
            return [np.full((H, W, 3), base + i // 4, dtype=np.uint8) for i in range(length)]
        src = os.path.join(self.dir, "src.mp4")
        _write(src, shot(30, 50) + shot(180, 31) + shot(90, 40))
        self.assertEqual(vp.find_cuts(src), (121, 24.0, [50, 81]))

    def test_a_part_is_filled_out_with_its_own_last_frames_in_reverse(self):
        frames = np.arange(6).reshape(6, 1, 1, 1)
        self.assertEqual(vp.mirror_tail(frames, 3).ravel().tolist(), [0, 1, 2, 3, 4, 5, 4, 3, 2])
        self.assertEqual(vp.mirror_tail(frames, 0).ravel().tolist(), [0, 1, 2, 3, 4, 5])
        # More to fill than the part has: back and forth.
        self.assertEqual(vp.mirror_tail(frames[:3], 6).ravel().tolist(), [0, 1, 2, 1, 0, 1, 2, 1, 0])
        self.assertEqual(vp.mirror_tail(frames[:1], 3).ravel().tolist(), [0, 0, 0, 0])

    def test_the_output_writes_only_the_frames_it_is_told_to_keep(self):
        import importlib
        package = types.ModuleType("parts_test_nodes")
        package.__path__ = [str(ROOT / "nodes")]
        with mock.patch.dict(sys.modules, {"parts_test_nodes": package, "folder_paths": types.ModuleType("folder_paths")}):
            module = importlib.import_module("parts_test_nodes.outputs")
            frames = np.stack([_coded(i) for i in list(range(30)) + [28, 27, 26]]).astype(np.float32) / 255.0
            for keep, expected in ((30, 30), (0, 33), (99, 33)):
                out = os.path.join(self.dir, f"keep{keep}")
                module.StimmaVideoOutput().execute(frames, fps=24, _stimma_output_dir=out, _stimma_keep_frames=keep)
                got = _read_all(os.path.join(out, "stimma_output_0000.mp4"))
                self.assertEqual(got, (list(range(30)) + [28, 27, 26])[:expected])

    def test_join_drops_the_overlap_and_keeps_the_sound_in_one_piece(self):
        src = os.path.join(self.dir, "src.mp4")
        _write(src, [_coded(i) for i in range(60)], audio=True)
        a, b = os.path.join(self.dir, "a.mp4"), os.path.join(self.dir, "b.mp4")
        _write(a, [_coded(i) for i in range(0, 41)])
        _write(b, [_coded(i) for i in range(35, 60)])
        out = os.path.join(self.dir, "out", "joined.mp4")
        info = vp.join_parts([(a, 0, 0), (b, 6, 0)], out, audio_source=src)
        self.assertEqual((info["frames"], info["width"], info["height"]), (60, W, H))
        self.assertEqual(_read_all(out), list(range(60)))
        self.assertTrue(vp._has_audio(out))

    def test_a_fractional_rate_comes_back_at_the_source_rate(self):
        a, b = os.path.join(self.dir, "a.mp4"), os.path.join(self.dir, "b.mp4")
        _write(a, [_coded(i) for i in range(0, 48)])
        _write(b, [_coded(i) for i in range(48, 96)])
        out = os.path.join(self.dir, "joined.mp4")
        info = vp.join_parts([(a, 0, 0), (b, 0, 0)], out, time_scale=vp.restored_rate_scale(24000 / 1001))
        self.assertEqual(info["frames"], 96)
        self.assertAlmostEqual(info["fps"], 24000 / 1001, places=2)
        self.assertEqual(_read_all(out), list(range(96)))

    def test_overlapping_parts_fade_into_each_other(self):
        # Two renderings of the same 60 frames: one dark, one bright. They share
        # frames 30-37, and the second also reaches back 4 frames it must drop.
        def shade(index, level):
            frame = _coded(index)
            frame[:8] = level
            return frame
        src = os.path.join(self.dir, "src.mp4")
        _write(src, [_coded(i) for i in range(60)], fps="24000/1001", audio=True)
        a, b = os.path.join(self.dir, "a.mp4"), os.path.join(self.dir, "b.mp4")
        _write(a, [shade(i, 40) for i in range(0, 38)])
        _write(b, [shade(i, 200) for i in range(26, 60)])
        out = os.path.join(self.dir, "joined.mp4")
        info = vp.join_parts([(a, 0, 0), (b, 4, 8)], out, audio_source=src,
                             time_scale=vp.restored_rate_scale(24000 / 1001))
        self.assertEqual(info["frames"], 60)
        self.assertAlmostEqual(info["fps"], 24000 / 1001, places=2)
        self.assertTrue(vp._has_audio(out))
        frames = vp.read_frames(out, list(range(60)))
        self.assertEqual([_decode(f) for f in frames], list(range(60)))
        level = [float(f[:6].mean()) for f in frames]
        self.assertTrue(all(abs(v - 40) < 6 for v in level[:30]), level[:30])
        self.assertTrue(all(abs(v - 200) < 6 for v in level[38:]), level[38:])
        ramp = level[29:39]
        self.assertEqual(ramp, sorted(ramp))
        self.assertTrue(all(b - a > 8 for a, b in zip(ramp[1:-1], ramp[2:-1])), ramp)


@unittest.skipUnless(HAVE_VIDEO, "needs OpenCV and ffmpeg")
class RunInPartsTests(unittest.TestCase):
    """The executor's loop, against a stand-in for ComfyUI that writes real video."""

    TOTAL = 400

    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="stimma_parts_test_")
        self.addCleanup(shutil.rmtree, self.dir, True)
        self.src = os.path.join(self.dir, "src.mp4")
        _write(self.src, [_coded(i) for i in range(self.TOTAL)], audio=True)
        self.prompt = {
            "2": {"class_type": "StimmaVideoParam", "inputs": {
                "video": "src.mp4", "part_frames": 97, "part_step": 8, "part_overlap": 0,
                "max_fps": 25, "target_fps": 0}},
            "15": {"class_type": "Upscale", "inputs": {"images": ["2", 0]}},
            "17": {"class_type": "StimmaVideoOutput", "inputs": {"frames": ["15", 0], "_stimma_output_dir": "x"}},
        }
        self.workflow = SimpleNamespace(tool_info={"slug": "upscale"}, output_nodes=[{"node_id": "17"}])
        self.instance = SimpleNamespace(delete_history=AsyncMock(), addr="test")
        self.progress = []
        self.context = SimpleNamespace(preview_frames=True, report_progress=AsyncMock(
            side_effect=lambda p, **kw: self.progress.append(p)))
        self.requests = []
        self.cap = 97
        self.failures = {}
        # The coded frames jump every 24, which would read as scene cuts.
        self.cuts = []
        patcher = mock.patch.object(vp, "find_cuts", lambda path: (*vp.probe_source(path), list(self.cuts)))
        patcher.start()
        self.addCleanup(patcher.stop)
        self.out_dir = os.path.join(self.dir, "out")
        fake = SimpleNamespace(get_annotated_filepath=lambda name: self.src)
        patcher = mock.patch.dict(sys.modules, {"folder_paths": fake})
        patcher.start()
        self.addCleanup(patcher.stop)
        patcher = mock.patch.object(executor, "_queue_and_monitor", self._comfy)
        patcher.start()
        self.addCleanup(patcher.stop)

    async def _comfy(self, instance, prompt, context, workflow, prompt_ids):
        """Take the part the way the video input does; return what a 1 + 8k tool would."""
        part = vp.parse_part(prompt["2"]["inputs"]["_stimma_part"])
        self.requests.append((part["start"], part["count"]) + ((part["pad"],) if part["pad"] else ()))
        prompt_ids.append(f"prompt-{len(self.requests)}")
        if self.failures.get(part["start"], 0) > 0:
            self.failures[part["start"]] -= 1
            raise executor._ExecutionError("ComfyUI execution error: out of memory")
        await context.report_progress(0.5)
        indices = vp.source_indices(part["start"], part["count"], part["source_frames"], part["source_fps"], 0, 25)
        frames = vp.mirror_tail(vp.read_frames(self.src, indices), part["pad"])
        keep = 1 + ((min(len(frames), self.cap) - 1) // 8) * 8
        # The video output writes only the frames that are the clip's own.
        keep = min(keep, prompt["17"]["inputs"].get("_stimma_keep_frames") or keep)
        out = os.path.join(prompt["17"]["inputs"]["_stimma_output_dir"], "stimma_output_0000.mp4")
        _write(out, list(frames[:keep]))
        await context.report_progress(0.9)
        return prompt_ids[-1]

    def _go(self):
        async def run():
            plan = await executor._plan_video_parts(self.prompt, self.workflow)
            self.assertIsNotNone(plan)
            await executor._run_in_parts(
                plan, self.prompt, self.workflow, self.context, self.instance, self.out_dir, {})
            return plan
        return _await(run())

    def _result(self):
        return os.path.join(self.out_dir, "17", "stimma_output_0000.mp4")

    def test_the_whole_clip_comes_back_frame_for_frame_with_its_sound(self):
        plan = self._go()
        self.assertEqual((plan["total"], plan["fps"]), (self.TOTAL, 24))
        self.assertEqual(self.requests, [(0, 97), (97, 97), (194, 97), (291, 57), (343, 57)])
        self.assertEqual(_read_all(self._result()), list(range(self.TOTAL)))
        self.assertTrue(vp._has_audio(self._result()))
        self.assertEqual(self.progress, sorted(self.progress))
        self.assertGreater(self.progress[0], 0.1)
        self.assertLessEqual(self.progress[-1], 0.9)
        self.assertEqual(sorted(c.args[0] for c in self.instance.delete_history.await_args_list),
                         [f"prompt-{i}" for i in range(1, 6)])
        self.assertEqual([p for p in os.listdir(tempfile.gettempdir())
                          if p.startswith("stimma_parts_") and p != os.path.basename(self.dir)
                          and os.path.getmtime(os.path.join(tempfile.gettempdir(), p)) >= self.started], [])

    def test_with_an_overlap_every_frame_still_comes_back_once(self):
        self.prompt["2"]["inputs"]["part_overlap"] = 8
        self._go()
        self.assertEqual(self.requests[:3], [(0, 97), (89, 97), (178, 97)])
        self.assertEqual(_read_all(self._result()), list(range(self.TOTAL)))
        self.assertTrue(vp._has_audio(self._result()))

    def test_joining_with_a_fade_leaves_brightness_alone(self):
        # Frames far from any join must come through as the tool wrote them.
        self.prompt["2"]["inputs"]["part_overlap"] = 8
        parts = {}
        real = self._comfy

        async def keep(instance, prompt, context, workflow, prompt_ids):
            result = await real(instance, prompt, context, workflow, prompt_ids)
            out = os.path.join(prompt["17"]["inputs"]["_stimma_output_dir"], "stimma_output_0000.mp4")
            part = vp.parse_part(prompt["2"]["inputs"]["_stimma_part"])
            parts[part["start"]] = vp.read_frames(out, [40])[0].astype(float).mean()
            return result

        with mock.patch.object(executor, "_queue_and_monitor", keep):
            self._go()
        joined = vp.read_frames(self._result(), [40, 89 + 40])
        self.assertAlmostEqual(float(joined[0].astype(float).mean()), parts[0], delta=1.0)
        self.assertAlmostEqual(float(joined[1].astype(float).mean()), parts[89], delta=1.0)

    def test_parts_end_on_scene_cuts_and_their_filling_is_left_behind(self):
        self.prompt["2"]["inputs"]["part_overlap"] = 8
        self.cuts = [90, 130, 300]
        plan = self._go()
        self.assertEqual(plan["cuts"], [90, 130, 300])
        self.assertEqual(self.requests, [
            (0, 90, 7),     # ends on the cut at 90, filled out to 97
            (90, 40, 1),    # one whole shot
            (130, 97),      # the next shot runs 170 frames: a full part of it
            (219, 81),      # shares 8 frames with that part and ends on the cut at 300
            (300, 57),
            (343, 57),
        ])
        self.assertEqual(_read_all(self._result()), list(range(self.TOTAL)))
        self.assertTrue(vp._has_audio(self._result()))

    def test_only_cuts_means_parts_are_copied_not_encoded_again(self):
        self.cuts = [96, 192, 288]
        with mock.patch.object(vp, "_join_blended", side_effect=AssertionError("no join here fades")), \
                mock.patch.object(vp, "_run_ffmpeg", wraps=vp._run_ffmpeg) as ffmpeg:
            self._go()
        encodes = [c.args[0] for c in ffmpeg.call_args_list if "libx264" in c.args[0]]
        self.assertEqual(len(encodes), 1, "only the last part, which reaches back two frames, is trimmed")
        self.assertEqual(self.requests[:3], [(0, 96, 1), (96, 96, 1), (192, 96, 1)])
        self.assertEqual(_read_all(self._result()), list(range(self.TOTAL)))

    def test_many_small_parts_are_not_mistaken_for_a_tool_that_falls_short(self):
        # 4-frame parts, every one returned whole: 100 runs must all be allowed.
        self.prompt["2"]["inputs"].update(part_frames=4, part_step=100)
        self.cap = 9999
        real = self._comfy

        async def whole(instance, prompt, context, workflow, prompt_ids):
            part = vp.parse_part(prompt["2"]["inputs"]["_stimma_part"])
            self.requests.append((part["start"], part["count"]))
            prompt_ids.append(f"prompt-{len(self.requests)}")
            frames = vp.read_frames(self.src, list(range(part["start"], part["start"] + part["count"])))
            _write(os.path.join(prompt["17"]["inputs"]["_stimma_output_dir"], "stimma_output_0000.mp4"), list(frames))
            return prompt_ids[-1]

        with mock.patch.object(executor, "_queue_and_monitor", whole):
            self._go()
        self.assertEqual(len(self.requests), 100)
        self.assertEqual(_read_all(self._result()), list(range(self.TOTAL)))

    def test_a_plan_that_stops_early_fails_the_job(self):
        real = vp.next_part
        with mock.patch.object(vp, "next_part", lambda position, *a: real(position, *a) if position < 97 else None):
            with self.assertRaises(RuntimeError) as raised:
                self._go()
        self.assertIn("stopped at 0:04 of 0:16", str(raised.exception))
        self.assertFalse(os.path.exists(self._result()))

    def test_a_part_that_fails_once_is_run_again(self):
        self.failures = {194: 1}
        self._go()
        self.assertEqual(self.requests.count((194, 97)), 2)
        self.assertEqual(_read_all(self._result()), list(range(self.TOTAL)))

    def test_a_part_that_fails_twice_fails_the_job_and_says_where(self):
        self.failures = {194: 2}
        with self.assertRaises(RuntimeError) as raised:
            self._go()
        self.assertIn("0:08 to 0:12 failed twice", str(raised.exception))
        self.assertIn("out of memory", str(raised.exception))
        self.assertFalse(os.path.exists(self._result()))

    def test_a_tool_that_returns_less_than_its_workflow_says_still_finishes(self):
        self.cap = 49
        self._go()
        self.assertEqual(self.requests[:3], [(0, 97), (49, 49), (98, 49)])
        self.assertEqual(_read_all(self._result()), list(range(self.TOTAL)))

    def test_a_clip_that_fits_in_one_part_is_an_ordinary_run(self):
        self.prompt["2"]["inputs"]["part_frames"] = 401
        self.assertIsNone(_await(executor._plan_video_parts(self.prompt, self.workflow)))
        self.prompt["2"]["inputs"]["part_frames"] = 0
        self.assertIsNone(_await(executor._plan_video_parts(self.prompt, self.workflow)))

    def test_a_workflow_with_more_than_one_result_is_not_cut(self):
        self.prompt["18"] = {"class_type": "StimmaImageOutput", "inputs": {}}
        self.assertIsNone(_await(executor._plan_video_parts(self.prompt, self.workflow)))

    def run(self, result=None):
        import time
        self.started = time.time() - 1
        return super().run(result)


if __name__ == "__main__":
    unittest.main()
