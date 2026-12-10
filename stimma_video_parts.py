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
import subprocess
import tempfile
from typing import List, Optional, Tuple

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


def next_part(position: int, total: int, part_frames: int, part_step: int = 1) -> Optional[Tuple[int, int, int]]:
    """The next part to run, as ``(start, count, drop)``.

    ``position`` is the first frame not yet covered. The tool accepts lengths
    ``part_frames - k * part_step``. Full parts follow one another with no
    overlap. What is left after the last full part is shared between the final
    two parts, so a clip never ends on a sliver that gives the model almost
    nothing to work from. A final part that is not an accepted length is
    anchored to the end of the clip and rounded up, so it reaches back over
    ``drop`` frames that are already covered; those are dropped from its head
    when the parts are joined. Returns None when nothing more can be run.
    """
    part_step = max(int(part_step), 1)
    remaining = total - position
    if remaining <= 0 or part_frames <= 0:
        return None
    if remaining >= 2 * part_frames:
        return position, part_frames, 0
    if remaining > part_frames:
        return position, _length_at_least(-(-remaining // 2), part_frames, part_step), 0
    up = _length_at_least(remaining, part_frames, part_step)
    if up == remaining:
        return position, remaining, 0
    if up <= total:
        return total - up, up, up - remaining
    # The whole clip is shorter than the smallest length that would hold the
    # tail: run what fits. Whatever no accepted length covers is left off.
    down = _length_at_most(remaining, part_frames, part_step)
    if down < 1:
        return None
    return position, down, 0


def estimated_parts(total: int, part_frames: int) -> int:
    return max(1, -(-total // max(part_frames, 1)))


# --- Reading ----------------------------------------------------------------


def probe_source(path: str) -> Tuple[int, float]:
    """Count a video's frames and read its rate, the way the node decodes it.

    Counting walks the file with the same decoder the node reads frames with,
    so a part's frame numbers mean the same thing in both places.
    """
    import cv2

    cap = cv2.VideoCapture(path)
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frames = 0
        while cap.grab():
            frames += 1
    finally:
        cap.release()
    return frames, fps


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
        }
    except (KeyError, TypeError, ValueError):
        return None
    if part["count"] <= 0 or part["start"] < 0 or part["source_frames"] <= 0:
        return None
    return part


# --- Joining ----------------------------------------------------------------


def probe_output(path: str) -> dict:
    """Frame count, size and rate of a finished part."""
    proc = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets",
         "-show_entries", "stream=nb_read_packets,width,height,r_frame_rate",
         "-of", "json", path],
        capture_output=True, text=True, check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Could not read video: {proc.stderr.strip()[-500:]}")
    streams = json.loads(proc.stdout or "{}").get("streams") or []
    if not streams:
        raise RuntimeError("The result has no video")
    stream = streams[0]
    num, _, den = str(stream.get("r_frame_rate") or "0/1").partition("/")
    fps = float(num) / float(den or 1) if float(den or 1) else 0.0
    return {
        "frames": int(stream.get("nb_read_packets") or 0),
        "width": int(stream.get("width") or 0),
        "height": int(stream.get("height") or 0),
        "fps": fps,
    }


def _has_audio(path: str) -> bool:
    proc = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=index",
         "-of", "csv=p=0", path],
        capture_output=True, text=True, check=False,
    )
    return proc.returncode == 0 and bool(proc.stdout.strip())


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


def join_parts(segments: List[Tuple[str, int]], output_path: str, *,
               audio_source: Optional[str] = None, time_scale: float = 1.0) -> dict:
    """Join finished parts into one video and return its ``probe_output``.

    ``segments`` are ``(path, drop)`` in order; ``drop`` frames are removed from
    the head of that part. Parts are copied, not re-encoded, except a part with
    frames to drop. Sound comes from ``audio_source`` in one piece, so it has no
    joins in it at all.
    """
    if not segments:
        raise ValueError("No parts to join")
    work = tempfile.mkdtemp(prefix="stimma_join_")
    try:
        paths = []
        for i, (path, drop) in enumerate(segments):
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
                escaped = path.replace("'", "'\\''")
                f.write(f"file '{escaped}'\n")

        picture = os.path.join(work, "picture.mp4")
        cmd = ["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0"]
        if abs(time_scale - 1.0) > 1e-9:
            cmd += ["-itsscale", f"{time_scale:.12f}"]
        cmd += ["-i", listing, "-map", "0:v:0", "-c", "copy", "-movflags", "+faststart", picture]
        _run_ffmpeg(cmd)
        info = probe_output(picture)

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
            os.replace(picture, output_path)
        return probe_output(output_path)
    finally:
        import shutil
        shutil.rmtree(work, ignore_errors=True)
