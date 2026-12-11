"""Working through a long video in parts.

A video tool usually takes a bounded number of frames per run: the model has a
frame budget, or the whole clip would not fit in memory as frames. When a
workflow's video input sets ``part_frames``, the provider runs the workflow once
per part and joins the results, so the tool takes a video of any length and the
caller still sees one job and one result.

This module holds what the video input node and the executor share: the frame
timeline of a clip, the plan for the next part, reading one part's frames, and
joining the finished parts. It imports nothing from ComfyUI.
"""

import json
import os
import shutil
import subprocess
import tempfile
from bisect import bisect_left, bisect_right
from collections import deque
from fractions import Fraction
from typing import List, Optional, Sequence, Tuple

# A source rate this close to a whole number is treated as that number when
# deciding whether the joined result needs its timestamps restored.
_RATE_EPSILON = 1e-3


# --- Frame timeline ---------------------------------------------------------


def timeline_fps(source_fps: float, target_fps: int = 0, max_fps: int = 0) -> int:
    """The whole-number rate the node reports for a clip's frames."""
    rounded = int(round(source_fps)) or 30
    if target_fps > 0:
        return int(target_fps)
    if max_fps > 0 and rounded > max_fps:
        return int(max_fps)
    return rounded


def timeline_frames(source_frames: int, source_fps: float, target_fps: int = 0, max_fps: int = 0) -> int:
    """How many frames the clip has once its rate has been conformed."""
    if source_frames <= 0:
        return 0
    rounded = int(round(source_fps)) or 30
    if target_fps > 0:
        if target_fps == rounded:
            return source_frames
        # Matches the whole-clip resample in StimmaVideoParam.
        return max(1, int(round(source_frames * target_fps / rounded)))
    if max_fps > 0 and rounded > max_fps:
        return int((source_frames - 1) * max_fps / source_fps) + 1
    return source_frames


def source_indices(start: int, count: int, source_frames: int, source_fps: float,
                   target_fps: int = 0, max_fps: int = 0) -> List[int]:
    """Source frame index for each of ``count`` timeline frames from ``start``.

    The list never decreases, so one forward pass over the file serves it.
    """
    total = timeline_frames(source_frames, source_fps, target_fps, max_fps)
    last = source_frames - 1
    rounded = int(round(source_fps)) or 30
    out = []
    for j in range(start, min(start + count, total)):
        if target_fps > 0 and target_fps != rounded:
            index = int(round(j * last / (total - 1))) if total > 1 else 0
        elif target_fps <= 0 and max_fps > 0 and rounded > max_fps:
            index = int(round(j * source_fps / max_fps))
        else:
            index = j
        out.append(min(max(index, 0), last))
    return out


# --- Planning ---------------------------------------------------------------


def _length_at_least(frames: int, part_frames: int, part_step: int) -> int:
    """Smallest length the tool accepts that holds ``frames`` (<= part_frames)."""
    return part_frames - ((part_frames - frames) // part_step) * part_step


def _length_at_most(frames: int, part_frames: int, part_step: int) -> int:
    """Largest length the tool accepts within ``frames``, or 0 when none fits."""
    steps = -(-(part_frames - frames) // part_step)
    return max(part_frames - steps * part_step, 0)


def _shot_start(position: int, cuts: Sequence[int]) -> int:
    """First frame of the shot that ``position`` is in."""
    i = bisect_right(cuts, position)
    return cuts[i - 1] if i else 0


def next_part(position: int, total: int, part_frames: int, part_step: int = 1,
              overlap: int = 0, cuts: Sequence[int] = ()) -> Optional[Tuple[int, int, int, int, int]]:
    """The next part to run, as ``(start, count, drop, blend, pad)``.

    ``position`` is the first frame not yet covered. The part is the clip's
    frames ``start`` to ``start + count``, followed by ``pad`` more that repeat
    its last frames in reverse. The tool accepts lengths ``part_frames - k *
    part_step``, and ``count + pad`` is always one of them.

    ``cuts`` are the frames where a new shot begins. A part ends on the first
    one that leaves it a fair length, so a part is a shot, or a few short ones.
    A join on a cut cannot be seen: the picture changes completely at that
    frame anyway. And a model renders a shot best when the shot is all it is
    given. The first frames of a shot come out soft when it starts part way
    into a part, and badly wrong when they are a part's last few frames. A part
    that ends on a cut is rarely an accepted length, so it is filled out with
    ``pad`` frames that are thrown away again.

    Only a shot longer than one part is joined inside the shot. There each
    part after the first starts ``overlap`` frames back, so neighbors share
    those frames and the join can fade from one to the other: ``blend`` is how
    many of this part's frames are faded with the end of the part before. A
    model renders each part a little differently, and a hard cut between two
    renderings of the same shot shows. The shared frames never reach back past
    the start of the shot.

    What is left of a long shot after the last full part is shared between two
    parts, so a shot never ends on a sliver that gives the model almost nothing
    to work from. A part that is not an accepted length reaches further back
    into its own shot when it can, and the extra ``drop`` frames are dropped
    from its head when the parts are joined. Returns None only when the clip is
    covered.
    """
    part_step = max(int(part_step), 1)
    remaining = total - position
    if remaining <= 0 or part_frames <= 0:
        return None
    cuts = sorted({int(c) for c in cuts if 0 < int(c) < total})
    shot = _shot_start(position, cuts)
    blend = max(min(int(overlap), position - shot, (part_frames - 1) // 2), 0)
    start = position - blend
    need = remaining + blend
    reach = start + part_frames
    # A part does not end on a cut sooner than this. A short last shot is
    # still its own part: at the end of the part before, it is the few frames
    # of a new shot that a model renders worst.
    least = shortest_part(part_frames)

    # End on the first scene cut far enough along, or on the end of the clip.
    end = next(
        (c for c in cuts if position + least <= c <= reach),
        total if total <= reach else None,
    )
    if end is None:
        # Only cuts too close to end a part on are in reach. End on the last
        # of them all the same: the shot after it may fit in a part whole, and
        # going on would join inside it.
        end = next((c for c in reversed(cuts) if position < c <= reach), None)
    if end is not None:
        count = end - start
        length = _length_at_least(count, part_frames, part_step)
        extra = length - count
        if extra == 0:
            return start, count, 0, blend, 0
        if start - extra >= shot:
            return start - extra, length, extra, blend, 0
        return start, count, 0, blend, extra

    # The shot runs past this part: join inside it.
    if need + blend > 2 * part_frames:
        count = part_frames
    else:
        # Two parts finish the clip, with one more overlap between them.
        half = -(-(need + blend) // 2)
        count = _length_at_least(half, part_frames, part_step)
    # Leave the next part a fair run of this shot before its next cut.
    i = bisect_left(cuts, start + count)
    if i < len(cuts) and cuts[i] - (start + count) < least:
        shorter = _length_at_most(cuts[i] - least - start, part_frames, part_step)
        if shorter - blend >= least:
            count = shorter
    return start, count, 0, blend, 0


def shortest_part(part_frames: int) -> int:
    """Fewest new frames a part is planned to cover, unless a short shot is all of it."""
    return max(part_frames // 8, 1)


# --- Reading ----------------------------------------------------------------


# A frame starts a new shot when it differs from the one before by at least
# this much (mean absolute difference of two thumbnails, 0-255) and by this
# many times what is usual for the frames around it. Both are set well above
# what fast motion reaches, so a cut that is missed costs a faded join and a
# cut that is not there is rare.
_CUT_SCORE = 12.0
_CUT_RATIO = 4.0
_CUT_NEIGHBORS = 4
_CUT_THUMBNAIL = (48, 27)


def _scan(path: str, score: bool):
    import cv2
    import numpy as np

    cap = cv2.VideoCapture(path)
    scores: List[float] = []
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frames = 0
        before = None
        while cap.grab():
            frames += 1
            if not score:
                continue
            ok, bgr = cap.retrieve()
            if not ok:
                # Not a frame the detector can judge; never call it a cut.
                scores.append(0.0)
                before = None
                continue
            small = cv2.resize(bgr, _CUT_THUMBNAIL, interpolation=cv2.INTER_AREA).astype(np.int16)
            scores.append(0.0 if before is None else float(np.abs(small - before).mean()))
            before = small
    finally:
        cap.release()
    return frames, fps, scores


def probe_source(path: str) -> Tuple[int, float]:
    """Count a video's frames and read its rate, the way the node decodes it.

    Counting walks the file with the same decoder the node reads frames with,
    so a part's frame numbers mean the same thing in both places.
    """
    frames, fps, _ = _scan(path, False)
    return frames, fps


def cuts_from_scores(scores: Sequence[float]) -> List[int]:
    """Frames that start a new shot, given each frame's change from the last."""
    cuts = []
    for i, value in enumerate(scores):
        if i == 0 or value < _CUT_SCORE:
            continue
        around = sorted(
            list(scores[max(i - _CUT_NEIGHBORS, 1):i]) + list(scores[i + 1:i + 1 + _CUT_NEIGHBORS])
        )
        usual = around[len(around) // 2] if around else 0.0
        if value >= _CUT_RATIO * usual:
            cuts.append(i)
    return cuts


def find_cuts(path: str) -> Tuple[int, float, List[int]]:
    """``probe_source`` plus the source frames where a new shot begins.

    Hard cuts only. A dissolve has no single frame to join on, so a part that
    ends inside one is joined like any other place inside a shot.
    """
    frames, fps, scores = _scan(path, True)
    return frames, fps, cuts_from_scores(scores)


def timeline_cuts(cuts: Sequence[int], source_frames: int, source_fps: float,
                  target_fps: int = 0, max_fps: int = 0) -> List[int]:
    """Where source-frame cuts fall on the conformed timeline."""
    indices = source_indices(
        0, timeline_frames(source_frames, source_fps, target_fps, max_fps),
        source_frames, source_fps, target_fps, max_fps,
    )
    placed = {bisect_left(indices, int(c)) for c in cuts}
    return sorted(j for j in placed if 0 < j < len(indices))


def mirror_tail(frames, pad: int):
    """``frames`` followed by ``pad`` more: its last frames again, in reverse.

    Fills a part out to a length the tool accepts with more of the same shot,
    so the model is never handed a few frames of the next one. When there are
    more to fill than the part has, it plays back and forth.
    """
    import numpy as np

    count = len(frames)
    if pad <= 0 or count == 0:
        return frames
    period = max(2 * count - 2, 1)
    steps = [(count + i) % period for i in range(int(pad))]
    return np.concatenate([frames, frames[[m if m < count else period - m for m in steps]]], axis=0)


def read_frames(path: str, indices: List[int]):
    """Decode the given source frames as one uint8 RGB array ``[N, H, W, 3]``.

    ``indices`` must not decrease. Frames before the first one are skipped
    without converting them, and reading stops after the last.
    """
    import cv2
    import numpy as np

    if not indices:
        raise ValueError("No frames requested")
    cap = cv2.VideoCapture(path)
    frames = []
    try:
        current = -1
        frame = None
        for wanted in indices:
            while current < wanted:
                if not cap.grab():
                    raise RuntimeError(
                        f"Video ended at frame {current + 1}; frame {wanted} was requested"
                    )
                current += 1
                frame = None
            if frame is None:
                ok, bgr = cap.retrieve()
                if not ok:
                    raise RuntimeError(f"Could not decode frame {wanted}")
                frame = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            frames.append(frame)
    finally:
        cap.release()
    return np.stack(frames, axis=0)


def parse_part(value) -> Optional[dict]:
    """The part the executor asked for, or None for the whole clip."""
    if not value:
        return None
    try:
        part = json.loads(value) if isinstance(value, str) else dict(value)
        part = {
            "start": int(part["start"]),
            "count": int(part["count"]),
            "source_frames": int(part["source_frames"]),
            "source_fps": float(part["source_fps"]),
            "pad": int(part.get("pad") or 0),
        }
    except (KeyError, TypeError, ValueError):
        return None
    if part["count"] <= 0 or part["start"] < 0 or part["source_frames"] <= 0 or part["pad"] < 0:
        return None
    return part


# --- Joining ----------------------------------------------------------------


def probe_output(path: str, *, count: bool = True) -> dict:
    """Frame count, size and rate of a finished video.

    With ``count`` the frames are walked with the decoder, which is exact;
    without it the count is the one the file states.
    """
    import cv2

    cap = cv2.VideoCapture(path)
    try:
        if not cap.isOpened():
            raise RuntimeError("The result is not a video that can be read")
        info = {
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0),
            "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0),
            "fps": float(cap.get(cv2.CAP_PROP_FPS) or 0.0),
        }
        frames = 0 if count else int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if frames <= 0:
            while cap.grab():
                frames += 1
        info["frames"] = frames
    finally:
        cap.release()
    return info


def _has_audio(path: str) -> bool:
    proc = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", path, "-map", "0:a:0", "-t", "0.05", "-f", "null", "-"],
        capture_output=True, text=True, check=False,
    )
    return proc.returncode == 0


def _run_ffmpeg(cmd: List[str]) -> None:
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {proc.stderr.strip()[-2000:]}")


def restored_rate_scale(source_fps: float, target_fps: int = 0, max_fps: int = 0) -> float:
    """Factor that puts a joined result back on the source's real rate.

    Frames travel through a workflow at a whole-number rate, so a 23.976 fps
    clip comes back stamped 24 fps and runs short by a frame every 42 seconds.
    Over a few seconds nobody can tell; over minutes the picture walks away
    from the sound. When the frames were passed through one for one, stretch
    the timestamps by this factor. 1.0 means leave them alone.
    """
    rounded = int(round(source_fps)) or 30
    if source_fps <= 0 or timeline_fps(source_fps, target_fps, max_fps) != rounded:
        return 1.0
    if abs(source_fps - rounded) < _RATE_EPSILON:
        return 1.0
    return rounded / source_fps


def _frame_rate(fps: float) -> str:
    """A frame rate as the exact fraction ffmpeg should stamp frames with."""
    rate = Fraction(fps).limit_denominator(1001)
    return f"{rate.numerator}/{rate.denominator}"


def _decoded(path: str, width: int, height: int):
    """Yield a video's frames as flat yuv420p arrays, the form the parts are stored in."""
    import numpy as np

    size = width * height * 3 // 2
    proc = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-i", path, "-map", "0:v:0",
         "-f", "rawvideo", "-pix_fmt", "yuv420p", "pipe:1"],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
    )
    try:
        while True:
            data = proc.stdout.read(size)
            if len(data) < size:
                break
            yield np.frombuffer(data, dtype=np.uint8)
    finally:
        proc.stdout.close()
        if proc.poll() is None:
            proc.kill()
        proc.wait()


def _join_blended(segments: List[Tuple[str, int, int]], picture: str, fps: float) -> None:
    """Join parts that overlap, fading each into the next, into ``picture``.

    Every frame is decoded and encoded once more, since the faded frames exist
    in neither part. Frames stay in the parts' own pixel format from decoder to
    encoder, so nothing but the fade changes their color or brightness. Only
    the frames being faded are held in memory.
    """
    import numpy as np

    first = probe_output(segments[0][0], count=False)
    width, height = first["width"], first["height"]
    errors = tempfile.TemporaryFile()
    writer = subprocess.Popen(
        ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "yuv420p",
         "-s", f"{width}x{height}", "-r", _frame_rate(fps), "-i", "pipe:0",
         "-c:v", "libx264", "-preset", "fast", "-crf", "16",
         "-pix_fmt", "yuv420p", "-movflags", "+faststart", picture],
        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=errors,
    )
    written = 0
    try:
        tail: list = []
        for i, (path, drop, blend) in enumerate(segments):
            hold = segments[i + 1][2] if i + 1 < len(segments) else 0
            # A short part before this one may have left fewer frames to fade
            # with than planned. The frames it did write are already out.
            drop += max(blend - len(tail), 0)
            blend = min(blend, len(tail))
            pending: deque = deque()
            kept = 0
            for number, frame in enumerate(_decoded(path, width, height)):
                if number < drop:
                    continue
                if kept < blend:
                    weight = (kept + 1) / (blend + 1)
                    mixed = tail[kept].astype(np.float32) * (1.0 - weight) + frame.astype(np.float32) * weight
                    frame = (mixed + 0.5).astype(np.uint8)
                kept += 1
                pending.append(frame)
                if len(pending) > hold:
                    writer.stdin.write(pending.popleft().tobytes())
                    written += 1
            tail = list(pending)
        writer.stdin.close()
    except BrokenPipeError:
        pass
    finally:
        if writer.stdin and not writer.stdin.closed:
            writer.stdin.close()
        code = writer.wait()
        errors.seek(0)
        message = errors.read().decode(errors="replace")
        errors.close()
    if code != 0:
        raise RuntimeError(f"ffmpeg failed: {message[-2000:]}")
    if written == 0:
        raise RuntimeError("The parts have no frames to join")


def _join_copied(segments: List[Tuple[str, int, int]], picture: str, time_scale: float, work: str) -> None:
    """Join parts that meet end to end, copying them without encoding again."""
    paths = []
    for i, (path, drop, _blend) in enumerate(segments):
        if drop > 0:
            trimmed = os.path.join(work, f"trim_{i:05d}.mp4")
            _run_ffmpeg([
                "ffmpeg", "-y", "-v", "error", "-i", path,
                "-vf", f"select='gte(n\\,{int(drop)})',setpts=N/FRAME_RATE/TB",
                "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "18",
                "-pix_fmt", "yuv420p", trimmed,
            ])
            path = trimmed
        paths.append(path)

    listing = os.path.join(work, "parts.txt")
    with open(listing, "w", encoding="utf-8") as f:
        for path in paths:
            escaped = path.replace("\\", "/").replace("'", "'\\''")
            f.write(f"file '{escaped}'\n")

    cmd = ["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0"]
    if abs(time_scale - 1.0) > 1e-9:
        cmd += ["-itsscale", f"{time_scale:.12f}"]
    cmd += ["-i", listing, "-map", "0:v:0", "-c", "copy", "-movflags", "+faststart", picture]
    _run_ffmpeg(cmd)


def join_parts(segments: List[Tuple[str, int, int]], output_path: str, *,
               audio_source: Optional[str] = None, time_scale: float = 1.0) -> dict:
    """Join finished parts into one video and return its ``probe_output``.

    ``segments`` are ``(path, drop, blend)`` in order: ``drop`` frames are
    removed from the head of that part, and its next ``blend`` frames are faded
    with the last frames of the part before. Parts that meet end to end are
    copied, not encoded again. Sound comes from ``audio_source`` in one piece,
    so it has no joins in it at all.
    """
    if not segments:
        raise ValueError("No parts to join")
    work = tempfile.mkdtemp(prefix="stimma_join_")
    try:
        picture = os.path.join(work, "picture.mp4")
        if any(blend > 0 for _, _, blend in segments):
            # Frames are stamped with the real rate as they are encoded.
            fps = probe_output(segments[0][0], count=False)["fps"] / time_scale
            _join_blended(segments, picture, fps)
        else:
            _join_copied(segments, picture, time_scale, work)
        info = probe_output(picture, count=False)

        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        if audio_source and _has_audio(audio_source) and info["frames"] > 0 and info["fps"] > 0:
            duration = info["frames"] / info["fps"]
            # Keep every frame: pad or trim the sound to the picture.
            _run_ffmpeg([
                "ffmpeg", "-y", "-v", "error", "-i", picture, "-i", audio_source,
                "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy",
                "-c:a", "aac", "-b:a", "192k", "-af", "apad", "-t", f"{duration:.6f}",
                "-movflags", "+faststart", output_path,
            ])
        else:
            shutil.move(picture, output_path)
        return probe_output(output_path, count=False)
    finally:
        shutil.rmtree(work, ignore_errors=True)
