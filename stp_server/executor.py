"""Workflow executor — injects values, handles LoRAs, captures output."""

import asyncio
import aiohttp
import copy
import hashlib
import json
import logging
import os
import random
import shutil
import tempfile
import time
from pathlib import Path
from typing import Dict, Any, List, Optional, TYPE_CHECKING

from .comfy_client import is_unreachable_error

if TYPE_CHECKING:
    from stimma_tools_protocol.provider import ExecutionContext
    from .discovery import DiscoveredWorkflow
    from .provider import StimmaPluginProvider

logger = logging.getLogger(__name__)

# Map Stimma node types to their "data" input field name
_INPUT_DATA_FIELDS = {
    "StimmaPromptParam": "default_text",
    "StimmaImageParam": "image",
    "StimmaMaskParam": "image",
    "StimmaImagesParam": "image",
    "StimmaVideoParam": "video",
    "StimmaVideosParam": "video",
    "StimmaAudioParam": "audio",
    "StimmaSeedParam": "value",
    "StimmaKeyframesParam": "_stimma_keyframes",
}

_PARAM_DATA_FIELDS = {
    "StimmaIntParam": "value",
    "StimmaFloatParam": "value",
    "StimmaStringParam": "value",
    "StimmaDropdownParam": "value",
    "StimmaBoolParam": "value",
}

# Pure output sinks with no downstream consumers. Stripped from STP jobs (when
# the workflow has Stimma output nodes) so generations leave no copies in
# ComfyUI's output directory.
_SINK_SAVE_TYPES = {
    "SaveImage",
    "SaveVideo",
    "SaveAnimatedWEBP",
    "SaveAnimatedPNG",
    "SaveAudio",
    "SaveAudioMP3",
    "SaveAudioOpus",
}


def _raise_preflight_error(workflow: "DiscoveredWorkflow") -> None:
    """Raise a clear, actionable error when a workflow has missing dependencies.

    Called at execution time so the user gets specific instructions about
    what to install/download before the workflow can run.
    """
    missing_nodes = []
    missing_models = []
    for w in workflow.warnings:
        if w.startswith("missing node: "):
            missing_nodes.append(w[14:])
        elif w.startswith("missing model: "):
            missing_models.append(w[15:])

    slug = workflow.tool_info.get("slug", "unknown")
    display_name = workflow.tool_info.get("display_name", slug)
    filename = os.path.basename(workflow.file_path)

    parts = [
        f'Cannot run "{display_name}" — this workflow has missing dependencies.',
        "",
    ]

    if missing_nodes:
        parts.append(f"Missing custom nodes ({len(missing_nodes)}):")
        for node_type in missing_nodes:
            parts.append(f"  - {node_type}")
        parts.append("")
        parts.append(
            "Install these custom nodes in ComfyUI Manager or manually place them "
            "in ComfyUI/custom_nodes/. Then restart ComfyUI."
        )
        parts.append("")

    if missing_models:
        parts.append(f"Missing models ({len(missing_models)}):")
        for model_info in missing_models:
            parts.append(f"  - {model_info}")
        parts.append("")
        parts.append(
            "Download these model files and place them in the appropriate ComfyUI "
            "models/ subfolder (e.g. models/checkpoints/, models/unet/, models/loras/)."
        )
        parts.append("")

    parts.append(
        f"To diagnose: open ComfyUI, load the workflow file ({filename}), "
        f"and check what nodes show as red/missing. ComfyUI Manager can help "
        f"find and install the required custom nodes and models."
    )

    raise RuntimeError("\n".join(parts))


def _summarize_queue_node_errors(
    node_errors: Dict[str, Any],
    prompt: Dict[str, Any],
    max_items: int = 6,
) -> str:
    """Create a readable one-line summary from ComfyUI queue-time node_errors."""
    details: List[str] = []
    for nid, nerr in node_errors.items():
        class_type = prompt.get(str(nid), {}).get("class_type", "?")
        if isinstance(nerr, dict):
            errs = nerr.get("errors", [])
            if errs and isinstance(errs, list):
                first = errs[0]
                if isinstance(first, dict):
                    msg = first.get("message") or first.get("details") or str(first)
                else:
                    msg = str(first)
            else:
                msg = nerr.get("error", str(nerr))
        else:
            msg = str(nerr)
        details.append(f"#{nid} ({class_type}): {msg}")
        if len(details) >= max_items:
            break

    more = len(node_errors) - len(details)
    if more > 0:
        details.append(f"... plus {more} more node error(s)")
    return "; ".join(details)


async def execute_workflow(
    context: "ExecutionContext",
    workflow: "DiscoveredWorkflow",
    parameters: dict,
    provider: "StimmaPluginProvider",
) -> dict:
    """Execute a discovered workflow via the STP protocol.

    Steps:
    1. Deep-copy the API prompt
    2. Inject Stimma node values (media inputs + scalar params) into the prompt
    3. Handle image/video/mask uploads to ComfyUI
    4. Inject LoRA loader nodes if needed
    5. Set up output capture directory
    6. Queue prompt to ComfyUI
    7. Monitor progress via websocket
    8. Capture output and upload to STP asset manager
    """
    start_time = time.time()

    # Step 0: Pre-flight validation — give excellent error messages for missing deps
    if workflow.warnings:
        _raise_preflight_error(workflow)

    # Step 1: Deep-copy prompt and strip nodes unknown to this ComfyUI instance.
    # Unknown nodes that other nodes depend on (e.g. group/component nodes)
    # are also stripped, along with all their transitive dependents.
    prompt = copy.deepcopy(workflow.api_prompt)
    object_info = provider.object_info or {}
    if object_info:
        unknown = {nid for nid, nd in prompt.items()
                   if nd.get("class_type") not in object_info}
        if unknown:
            unknown_types = sorted({prompt[nid].get("class_type", "?") for nid in unknown})

            # Find nodes that transitively depend on unknown nodes
            to_remove = set(unknown)
            changed = True
            while changed:
                changed = False
                for nid, nd in list(prompt.items()):
                    if nid in to_remove:
                        continue
                    for inp_val in nd.get("inputs", {}).values():
                        if isinstance(inp_val, list) and len(inp_val) == 2 and isinstance(inp_val[0], str):
                            if inp_val[0] in to_remove:
                                to_remove.add(nid)
                                changed = True
                                break

            for nid in sorted(to_remove):
                ct = prompt[nid].get("class_type", "?")
                if nid in unknown:
                    logger.info(f"Stripping unknown node '{ct}' (#{nid}) from prompt")
                else:
                    logger.info(f"Stripping dependent node '{ct}' (#{nid}) — depends on missing node")
                del prompt[nid]

            if not prompt:
                raise RuntimeError(
                    f"Workflow cannot execute: all nodes depend on missing types: "
                    f"{unknown_types}. These may be ComfyUI component/group nodes "
                    f"that need to be expanded. Try re-saving the workflow without group nodes."
                )

    # A completed render survives mandatory upload failure. Retrying this exact
    # execution captures those files instead of sampling again.
    receipt_key = hashlib.sha256(json.dumps([context.request_id, workflow.api_prompt], sort_keys=True).encode()).hexdigest()
    receipt = Path(tempfile.gettempdir()) / "stimma-capture-receipts" / (receipt_key + ".json")
    if receipt.is_file():
        saved = json.loads(receipt.read_text())
        async with provider.comfy_client.acquire() as instance:
            recovered = await _capture_output(saved["output_dir"], {}, context, instance, saved["prompt_id"])
        recovered["generation_time"] = saved["generation_time"]
        shutil.rmtree(saved["output_dir"], ignore_errors=True)
        receipt.unlink(missing_ok=True)
        return recovered

    # Step 2: Create temp output directory
    output_dir = tempfile.mkdtemp(prefix="stimma_output_")

    # Files this job uploads into ComfyUI's input directory — removed after the
    # job so user assets don't accumulate on the ComfyUI side.
    uploaded_files: List[str] = []
    context._stimma_uploaded_files = uploaded_files

    comfy = provider.comfy_client
    base_prompt = prompt
    attempts_left = max(1, len(getattr(comfy, "instances", []) or [1]))
    try:
        while True:
            prompt = copy.deepcopy(base_prompt)
            attempts_left -= 1
            leased = None
            try:
                # Acquire a ComfyUI instance for the full job lifecycle. The worker
                # holds the instance until output capture completes, so the next job
                # only lands here once the GPU is actually idle.
                async with comfy.acquire() as instance:
                    leased = instance
                    logger.info(f"Acquired ComfyUI instance {instance.addr} for job")

                    # Step 3: Inject media/prompt/seed/resolution values (uploads go to the acquired instance)
                    unprovided = await _inject_fields(
                        prompt, workflow, parameters, context, instance
                    )

                    # Step 3.5: Strip unprovided optional input chains
                    # When optional inputs (e.g. reference image for i2i) aren't provided,
                    # remove them and cascade through required dependents so the downstream
                    # nodes that expect those inputs are also removed, while nodes with
                    # optional references to them survive.
                    if unprovided:
                        _strip_unprovided_input_chains(prompt, unprovided, object_info)

                    # Step 4: Inject parameter values
                    _inject_params(prompt, workflow, parameters)

                    # Step 4.5: Resolve Stimma node link references to literal values.
                    # Stimma nodes are unknown to ComfyUI and will be stripped — this
                    # prevents dependent ComfyUI nodes from being stripped too, and
                    # fixes STRING→COMBO type mismatches (e.g. sampler_name, scheduler).
                    from .discovery import _resolve_stimma_links
                    _resolve_stimma_links(prompt)

                    # Step 5: Inject checkpoints
                    if workflow.checkpoint_nodes:
                        _inject_checkpoints(prompt, workflow, parameters, provider)

                    # Step 5.5: Inject LoRAs
                    if workflow.lora_nodes:
                        _inject_loras(prompt, workflow, parameters, provider)

                    # Step 5.6: Strip plain save-sink nodes (SaveImage/SaveVideo etc.).
                    # They exist for in-editor use; on STP jobs they would leave a copy
                    # of every generation in ComfyUI's output directory. Stimma output
                    # nodes capture the real result, so only strip when those exist —
                    # workflows without them rely on history capture from these sinks.
                    if workflow.output_nodes:
                        sink_ids = [nid for nid, nd in prompt.items()
                                    if nd.get("class_type") in _SINK_SAVE_TYPES]
                        for nid in sink_ids:
                            logger.info(
                                f"Stripping save-sink node '{prompt[nid].get('class_type')}' (#{nid}) — "
                                "no residue in ComfyUI output dir"
                            )
                            del prompt[nid]

                    # Step 6: Inject output directory
                    _inject_output_dir(prompt, workflow, output_dir, provider.object_info)
                    _hydrate_missing_widget_defaults(prompt, object_info)
                    if workflow.output_nodes:
                        logger.info(f"Injected output dir into {len(workflow.output_nodes)} output nodes")
                    else:
                        logger.warning("No Stimma output nodes — will fall back to history capture")

                    # Step 7: Queue and monitor (see _queue_and_monitor).
                    await context.report_progress(0.1)

                    node_types = {nd.get("class_type") for nd in prompt.values()}
                    logger.info(f"Prompt has {len(prompt)} nodes, class_types: {sorted(node_types)}")

                    prompt_id = None
                    prompt_ids: List[str] = []
                    try:
                        # Step 7.5: A video input that sets a part size is worked
                        # through in parts: the same workflow once per part, joined
                        # into one result.
                        parts = await _plan_video_parts(prompt, workflow)
                        gen_start = time.time()
                        if parts is not None:
                            # Leaves prompt_ids empty: each part's history entry is
                            # dropped as it lands, and capture reads the joined file.
                            await _run_in_parts(
                                parts, prompt, workflow, context, instance, output_dir,
                                provider.object_info,
                            )
                        else:
                            await _queue_and_monitor(instance, prompt, context, workflow, prompt_ids)
                        t_gen = time.time() - gen_start
                        prompt_id = prompt_ids[-1] if prompt_ids else None

                        await context.report_progress(0.9)

                        # Step 9: Capture output
                        t_cap0 = time.time()
                        expected_output_node_ids = [
                            nid for nid, nd in prompt.items()
                            if nd.get("class_type") in {"StimmaImageOutput", "StimmaVideoOutput", "StimmaAudioOutput"}
                        ]
                        receipt.parent.mkdir(parents=True, exist_ok=True)
                        pending_receipt = receipt.with_suffix(".tmp")
                        pending_receipt.write_text(json.dumps({"output_dir": output_dir, "prompt_id": prompt_id,
                                                               "generation_time": time.time() - start_time}))
                        os.replace(pending_receipt, receipt)
                        result = await _capture_output(
                            output_dir,
                            prompt,
                            context,
                            instance,
                            prompt_id,
                            expected_output_node_ids=expected_output_node_ids,
                        )
                        receipt.unlink(missing_ok=True)
                        t_cap = time.time() - t_cap0
                    finally:
                        # Privacy: drop the job's ComfyUI history entries (they hold the
                        # full prompt, including user text). Runs after capture — the
                        # history-fallback capture path and error reporters have already
                        # read what they need by now.
                        for queued_id in prompt_ids:
                            try:
                                await instance.delete_history(queued_id)
                                logger.debug(f"Deleted ComfyUI history entry {queued_id}")
                            except Exception as e:
                                logger.warning(f"Could not delete history entry {queued_id}: {e}")

                    await context.report_progress(1.0)

                    generation_time = time.time() - start_time
                    # gen = ComfyUI queue->complete; cap = output read+upload; the rest
                    # (inject/queue/ws) is provider overhead and should be ~0.
                    overhead = generation_time - t_gen - t_cap
                    logger.info(
                        f"Workflow {workflow.tool_info['slug']} completed in {generation_time:.2f}s "
                        f"(gen {t_gen:.2f}s, capture {t_cap:.2f}s, overhead {overhead:.2f}s)"
                    )

                    result["generation_time"] = generation_time
                    return result

            except Exception as e:
                # The instance could not be reached at all (it went down since
                # the monitor last looked): route around it and run the job on
                # a healthy one instead of failing.
                if leased is None or not is_unreachable_error(e, leased.addr):
                    raise
                comfy.mark_unreachable(leased)
                if attempts_left <= 0:
                    raise RuntimeError(
                        f"ComfyUI instance {leased.addr} is unreachable and no other instance could take the job"
                    ) from e
                logger.warning(f"ComfyUI instance {leased.addr} unreachable; retrying job on another instance")

    finally:
        # Failed mandatory capture is retryable without re-running the graph.
        if not receipt.exists():
            shutil.rmtree(output_dir, ignore_errors=True)
        # Privacy: remove this job's uploaded assets from ComfyUI's input dir
        _cleanup_uploaded_inputs(uploaded_files)


async def _queue_and_monitor(
    instance,
    prompt: Dict[str, Any],
    context,
    workflow: "DiscoveredWorkflow",
    prompt_ids: List[str],
) -> str:
    """Queue one prompt and wait for it to finish. Returns its prompt id.

    The id is appended to ``prompt_ids`` as soon as ComfyUI assigns it, so the
    caller can clean up after a prompt that failed or was cancelled.
    """
    # Connect the monitoring websocket BEFORE queueing. ComfyUI broadcasts
    # execution events live; a prompt that finishes before we connect would
    # have its "complete" signal sent to nobody, leaving the monitor to hang.
    # Connecting first closes that race and also overlaps the (localhost)
    # handshake with prompt validation.
    previews_enabled = getattr(context, "preview_frames", True)
    prompt_id = None
    ws = await instance.connect_ws(preview_frames=previews_enabled)
    try:
        queue_response = await instance.queue_prompt(prompt, preview_frames=previews_enabled)
        queue_node_errors = queue_response.get("node_errors", {}) if isinstance(queue_response, dict) else {}
        if queue_node_errors:
            summary = _summarize_queue_node_errors(queue_node_errors, prompt)
            logger.error("ComfyUI accepted prompt with node_errors: %s", summary)
            raise RuntimeError(
                "ComfyUI prompt has node validation errors (execution may skip outputs): "
                f"{summary}"
            )
        prompt_id = queue_response["prompt_id"]
        prompt_ids.append(prompt_id)
        logger.info(f"Queued prompt {prompt_id} on {instance.addr}")
        try:
            from .manage import jobs as _mjobs
            _mjobs.register(
                prompt_id,
                (workflow.tool_info or {}).get("display_name") or context.tool.display_name,
                context.request_id, instance.addr,
            )
        except Exception:
            pass

        await _monitor_execution(ws, prompt_id, context)
        return prompt_id
    except asyncio.CancelledError:
        if prompt_id:
            try:
                await instance.cancel_prompt(prompt_id)
            except Exception:
                logger.exception("Could not cancel ComfyUI prompt %s", prompt_id)
        raise
    finally:
        # Tear the monitoring socket down in the background. A graceful
        # ws close handshake blocks until ComfyUI acks it, and ComfyUI's
        # event loop is busy with post-execution work for ~0.5s right
        # after a job finishes — so awaiting the close here would tack
        # that latency onto every generation. We already have the
        # completion signal and the output file, so let it close async.
        _schedule_ws_close(ws)
        try:
            from .manage import jobs as _mjobs
            _mjobs.unregister(prompt_id)
        except Exception:
            pass


# --- Long videos: one workflow run per part ----------------------------------

# A part that fails while running is tried once more before the job fails.
_PART_ATTEMPTS = 2

# A tool that returns fewer frames than it was sent gets smaller parts. One
# that goes on doing it does not line up with its workflow's settings at all.
_SHORT_PARTS = 16


class _ExecutionError(RuntimeError):
    """ComfyUI reported an error while running a prompt.

    Distinct from a prompt it refused or one that was interrupted: a part of a
    long video that fails this way is worth one more try.
    """


class _PartProgress:
    """Stands in for the execution context while one part runs.

    Each part reports its own 0.1-0.9 progress; this places that inside the
    part's share of the whole video, so the caller sees one bar for one job.
    """

    def __init__(self, context, done_frames: int, part_frames: int, total_frames: int, high: List[float]):
        self._context = context
        self._done = done_frames
        self._part = part_frames
        self._total = max(total_frames, 1)
        # Shared by every part of the job: a part that is run again starts
        # over, and the bar must not go backwards when it does.
        self._high = high

    def __getattr__(self, name):
        return getattr(self._context, name)

    async def report_progress(self, progress, preview=None, preview_meta=None):
        within = min(max((float(progress) - 0.1) / 0.8, 0.0), 1.0)
        overall = 0.1 + 0.8 * (self._done + within * self._part) / self._total
        overall = self._high[0] = max(min(overall, 0.9), self._high[0])
        kwargs = {}
        if preview is not None:
            kwargs["preview"] = preview
        if preview_meta is not None:
            kwargs["preview_meta"] = preview_meta
        await self._context.report_progress(overall, **kwargs)


def _clock(frames: int, fps: float) -> str:
    seconds = int(frames / fps) if fps > 0 else 0
    return f"{seconds // 60}:{seconds % 60:02d}"


async def _plan_video_parts(prompt: Dict[str, Any], workflow: "DiscoveredWorkflow") -> Optional[dict]:
    """Decide whether this job runs in parts, and measure the clip if so.

    Returns None for the ordinary single run: no video input sets a part size,
    the clip already fits in one part, or the workflow is not one a clip can be
    cut for (it must have exactly one video output and nothing else).
    """
    sized = [
        (nid, nd) for nid, nd in prompt.items()
        if nd.get("class_type") == "StimmaVideoParam"
        and int(nd.get("inputs", {}).get("part_frames") or 0) > 0
        and isinstance(nd.get("inputs", {}).get("video"), str)
    ]
    if not sized:
        return None
    outputs = [
        (nid, nd.get("class_type")) for nid, nd in prompt.items()
        if nd.get("class_type") in {"StimmaImageOutput", "StimmaVideoOutput", "StimmaAudioOutput"}
    ]
    if len(sized) != 1 or len(outputs) != 1 or outputs[0][1] != "StimmaVideoOutput":
        logger.warning(
            "Video input sets a part size, but the workflow needs exactly one sized video input "
            "and one video output to run in parts; running the whole clip at once"
        )
        return None

    node_id, node = sized[0]
    inputs = node["inputs"]
    part_frames = int(inputs.get("part_frames") or 0)
    part_step = max(int(inputs.get("part_step") or 1), 1)
    part_overlap = max(int(inputs.get("part_overlap") or 0), 0)
    target_fps = int(inputs.get("target_fps") or 0)
    max_fps = int(inputs.get("max_fps") or 0)

    try:
        import folder_paths  # ComfyUI runtime module
        from stimma_video_parts import find_cuts, timeline_cuts, timeline_fps, timeline_frames
        path = folder_paths.get_annotated_filepath(inputs["video"])
        if not os.path.isfile(path):
            raise FileNotFoundError(path)
        source_frames, source_fps, source_cuts = await asyncio.to_thread(find_cuts, path)
    except Exception as e:
        logger.warning("Could not measure the input video (%s); running the whole clip at once", e)
        return None
    if source_frames <= 0 or source_fps <= 0:
        return None

    total = timeline_frames(source_frames, source_fps, target_fps, max_fps)
    if total <= part_frames:
        return None
    return {
        "video_node": node_id,
        "output_node": outputs[0][0],
        "path": path,
        "source_frames": source_frames,
        "source_fps": source_fps,
        "target_fps": target_fps,
        "max_fps": max_fps,
        "fps": timeline_fps(source_fps, target_fps, max_fps),
        "total": total,
        "part_frames": part_frames,
        "part_step": part_step,
        "part_overlap": part_overlap,
        # Frames where a new shot begins: parts end on these when they can.
        "cuts": timeline_cuts(source_cuts, source_frames, source_fps, target_fps, max_fps),
    }


async def _run_in_parts(
    plan: dict,
    prompt: Dict[str, Any],
    workflow: "DiscoveredWorkflow",
    context,
    instance,
    output_dir: str,
    object_info,
) -> None:
    """Run the workflow once per part of the clip and join the results.

    Every part is checked when it lands, and the join is built from the frames
    that actually came back. A tool that returns fewer frames than it was sent
    (a node pack lowered its limit) costs extra parts, never a broken video.
    The joined file lands where a single run's output would, so capture does
    not know the difference.
    """
    from stimma_video_parts import (
        join_parts, next_part, probe_output, restored_rate_scale,
    )

    total = plan["total"]
    part_frames = plan["part_frames"]
    part_step = plan["part_step"]
    overlap = plan["part_overlap"]
    cuts = plan.get("cuts") or []
    fps = plan["fps"]
    logger.info(
        "Running %s in parts: %d frames (%s) at %d fps with %d scene cuts, up to %d frames per part, "
        "%d shared where a part ends inside a shot",
        workflow.tool_info.get("slug"), total, _clock(total, fps), fps, len(cuts), part_frames, overlap,
    )

    parts_root = tempfile.mkdtemp(prefix="stimma_parts_")
    segments: List[tuple] = []
    first = None
    position = 0
    high = [0.1]
    # History entries of finished parts. ComfyUI writes an entry a moment after
    # it reports the prompt done, so each is dropped once the next part is
    # under way rather than the instant its own part finishes.
    finished_ids: List[str] = []

    async def drop_history():
        while finished_ids:
            queued_id = finished_ids.pop()
            try:
                await instance.delete_history(queued_id)
            except Exception as e:
                logger.warning(f"Could not delete history entry {queued_id}: {e}")
    short_parts = 0
    try:
        while True:
            planned = next_part(position, total, part_frames, part_step, overlap, cuts)
            if planned is None:
                break
            start, count, drop, blend, pad = planned
            # Frames at the head of this part that are already covered.
            covered = drop + blend
            index = len(segments)

            part_prompt = copy.deepcopy(prompt)
            part_prompt[plan["video_node"]]["inputs"]["_stimma_part"] = json.dumps({
                "start": start, "count": count, "pad": pad,
                "source_frames": plan["source_frames"], "source_fps": plan["source_fps"],
            })
            part_dir = os.path.join(parts_root, f"{index:05d}")
            _inject_output_dir(part_prompt, workflow, part_dir, object_info)
            if pad:
                # The frames that only fill the part out are never encoded.
                part_prompt[plan["output_node"]]["inputs"]["_stimma_keep_frames"] = count
            part_file = os.path.join(part_dir, plan["output_node"], "stimma_output_0000.mp4")
            progress = _PartProgress(context, position, count - covered, total, high)
            span = f"{_clock(position, fps)} to {_clock(start + count, fps)}"

            # The stale-file sweep at ComfyUI startup removes day-old uploads.
            # Keep this one fresh for as long as the job is using it.
            try:
                os.utime(plan["path"])
            except OSError:
                pass

            for attempt in range(1, _PART_ATTEMPTS + 1):
                shutil.rmtree(part_dir, ignore_errors=True)
                part_ids: List[str] = []
                try:
                    await _queue_and_monitor(instance, part_prompt, progress, workflow, part_ids)
                    break
                except _ExecutionError as e:
                    if attempt == _PART_ATTEMPTS:
                        raise RuntimeError(f"The part of the video from {span} failed twice: {e}") from e
                    logger.warning("Part %d (%s) failed, trying it once more: %s", index + 1, span, e)
                finally:
                    # Nothing is read from history for a part. Earlier parts'
                    # entries are safe to drop by now; this one's goes next time.
                    await drop_history()
                    finished_ids.extend(part_ids)

            if not os.path.isfile(part_file):
                raise RuntimeError(f"The part of the video from {span} produced no video")
            info = await asyncio.to_thread(probe_output, part_file)
            returned = info["frames"]
            if returned > count:
                raise RuntimeError(
                    f"The tool returned {returned} frames for {count}: its output does not line up "
                    "frame for frame with its input, so it cannot run in parts"
                )
            if returned - covered <= 0:
                raise RuntimeError(f"The part of the video from {span} came back with no new frames")
            if first is None:
                first = info
            elif (info["width"], info["height"]) != (first["width"], first["height"]) or abs(info["fps"] - first["fps"]) > 1e-3:
                raise RuntimeError(
                    f"The part of the video from {span} came back as {info['width']}x{info['height']} at "
                    f"{info['fps']:g} fps; earlier parts were {first['width']}x{first['height']} at {first['fps']:g} fps"
                )
            if returned < count:
                # The tool took less than it was sent. Carry on from where its
                # frames stop, in parts of the size it is really returning.
                logger.warning(
                    "Part %d returned %d of %d frames; continuing in parts of %d",
                    index + 1, returned, count, returned,
                )
                part_frames = min(part_frames, returned)
                short_parts += 1
                if short_parts > _SHORT_PARTS:
                    raise RuntimeError(
                        "The video could not be finished in parts: the tool kept returning fewer frames than it was sent"
                    )

            segments.append((part_file, drop, blend))
            position = start + returned
            logger.info("Part %d done: %s (%d of %d frames)", index + 1, span, position, total)

        if not segments:
            raise RuntimeError("The video has no frames this tool can take")
        if position < total:
            # Never hand back a video that stops early as if it were whole.
            raise RuntimeError(
                f"The video could not be finished in parts: it stopped at {_clock(position, fps)} "
                f"of {_clock(total, fps)}"
            )

        final_path = os.path.join(output_dir, plan["output_node"], "stimma_output_0000.mp4")
        join = asyncio.ensure_future(asyncio.to_thread(
            join_parts, segments, final_path,
            audio_source=plan["path"],
            time_scale=restored_rate_scale(plan["source_fps"], plan["target_fps"], plan["max_fps"]),
        ))
        try:
            joined = await asyncio.shield(join)
        except asyncio.CancelledError:
            # The join cannot be stopped part way. Let it finish before the
            # caller clears the job's files, so it does not write into a
            # directory that has just been removed.
            try:
                await join
            except BaseException:
                pass
            raise
        logger.info(
            "Joined %d parts: %d frames, %dx%d at %g fps",
            len(segments), joined["frames"], joined["width"], joined["height"], joined["fps"],
        )
    finally:
        try:
            await drop_history()
        finally:
            shutil.rmtree(parts_root, ignore_errors=True)


def _cleanup_uploaded_inputs(uploaded_files: List[str]) -> None:
    """Delete this job's uploaded assets from ComfyUI's input directory.

    Uploads are uniquely named per request (stimma_upload_<request>_<hex>), so
    nothing else can reference them; removing them keeps user media from
    accumulating on the ComfyUI side.
    """
    if not uploaded_files:
        return
    try:
        import folder_paths  # ComfyUI runtime module
        input_dir = folder_paths.get_input_directory()
    except Exception:
        return

    for name in uploaded_files:
        base = os.path.basename(str(name))
        if not base.startswith("stimma_upload_"):
            # Only ever delete files we know we created
            continue
        path = os.path.join(input_dir, base)
        try:
            if os.path.isfile(path):
                os.remove(path)
                logger.debug(f"Removed uploaded input {base}")
        except OSError as e:
            logger.warning(f"Could not remove uploaded input {base}: {e}")


async def _inject_fields(
    prompt: Dict[str, Any],
    workflow: "DiscoveredWorkflow",
    input_data: dict,
    context: "ExecutionContext",
    instance,
) -> List[str]:
    """Inject Stimma field values (media/prompt/seed/resolution) into the prompt dict.

    Returns list of node IDs for optional fields that weren't provided.
    """
    unprovided_node_ids = []

    image_values = input_data.get("input_images")
    if image_values is None:
        image_values = []
    elif not isinstance(image_values, list):
        image_values = [image_values]

    video_values = input_data.get("input_videos")
    if video_values is None:
        video_values = []
    elif not isinstance(video_values, list):
        video_values = [video_values]

    audio_values = input_data.get("input_audios")
    if audio_values is None:
        audio_values = []
    elif not isinstance(audio_values, list):
        audio_values = [audio_values]

    if "reference-to-video" in (workflow.tool_info.get("task_types", []) or []):
        keyframe_values = [
            input_data.get(n.get("name", ""))
            for n in workflow.field_nodes
            if n["class_type"] == "StimmaKeyframesParam"
        ]
        if not image_values and not video_values and not audio_values and not any(keyframe_values):
            raise RuntimeError(
                "Reference-to-video requires at least one reference image, video, audio file, or keyframe"
            )

    logger.warning(
        "Stimma input ingest: keys=%s input_images=%d input_media_ids=%d input_videos=%d input_video_media_ids=%d",
        sorted(list(input_data.keys())),
        len(input_data.get("input_images") or []) if isinstance(input_data.get("input_images"), list) else (1 if input_data.get("input_images") else 0),
        len(input_data.get("input_media_ids") or []) if isinstance(input_data.get("input_media_ids"), list) else (1 if input_data.get("input_media_ids") else 0),
        len(input_data.get("input_videos") or []) if isinstance(input_data.get("input_videos"), list) else (1 if input_data.get("input_videos") else 0),
        len(input_data.get("input_video_media_ids") or []) if isinstance(input_data.get("input_video_media_ids"), list) else (1 if input_data.get("input_video_media_ids") else 0),
    )
    logger.warning(
        "Stimma normalized media: image_values=%d video_values=%d audio_values=%d image_sample=%s",
        len(image_values),
        len(video_values),
        len(audio_values),
        image_values[:3],
    )

    image_cursor = 0
    video_cursor = 0
    audio_cursor = 0

    for node in workflow.field_nodes:
        node_id = node["node_id"]
        class_type = node["class_type"]
        data_field = _INPUT_DATA_FIELDS.get(class_type)

        if not data_field or node_id not in prompt:
            continue

        if class_type == "StimmaPromptParam":
            field_name = node.get("name", "")
            value = input_data.get(field_name)
            if value is not None:
                prompt[node_id]["inputs"][data_field] = value
            continue

        if class_type == "StimmaMaskParam":
            field_name = node.get("name", "")
            value = input_data.get(field_name)
            if value is None or (isinstance(value, list) and not value):
                # Keep existing optional-chain behavior for mask nodes.
                is_required = node.get("inputs", {}).get("required", True)
                if not is_required:
                    unprovided_node_ids.append(node_id)
                continue
            asset_id = value[0] if isinstance(value, list) else value
            uploaded_name = await _download_and_upload_image(asset_id, context, instance)
            prompt[node_id]["inputs"][data_field] = uploaded_name
            continue

        if class_type == "StimmaImageParam":
            is_required = bool(node.get("inputs", {}).get("required", True))
            max_items = 1
            consumed = image_values[image_cursor:image_cursor + max_items]
            image_cursor += len(consumed)
            logger.warning(
                "Node %s StimmaImageParam consume: requested=%d consumed=%d cursor=%d",
                node_id,
                max_items,
                len(consumed),
                image_cursor,
            )

            if not consumed:
                if is_required:
                    raise RuntimeError("Missing required input_images (expected at least 1 image)")
                unprovided_node_ids.append(node_id)
                continue

            uploaded_name = await _download_and_upload_image(consumed[0], context, instance)
            prompt[node_id]["inputs"][data_field] = uploaded_name
            continue

        if class_type == "StimmaImagesParam":
            min_items = int(node.get("inputs", {}).get("min_images", 1))
            max_items = int(node.get("inputs", {}).get("max_images", 3))
            consumed = image_values[image_cursor:image_cursor + max_items]
            image_cursor += len(consumed)
            logger.warning(
                "Node %s StimmaImagesParam consume: min=%d max=%d consumed=%d cursor=%d values=%s",
                node_id,
                min_items,
                max_items,
                len(consumed),
                image_cursor,
                consumed[:10],
            )

            if not consumed:
                if min_items == 0:
                    unprovided_node_ids.append(node_id)
                    continue
                raise RuntimeError(
                    f"Missing required input_images (expected at least {min_items} images)"
                )
            if len(consumed) < min_items:
                raise RuntimeError(
                    f"Missing required input_images (got {len(consumed)}, expected at least {min_items})"
                )

            uploaded_names = []
            for asset_id in consumed:
                uploaded_names.append(await _download_and_upload_image(asset_id, context, instance))
            prompt[node_id]["inputs"][data_field] = uploaded_names[0]
            prompt[node_id]["inputs"].pop("_stimma_images", None)
            expanded = _expand_stimma_images_reference_chains(prompt, node_id, uploaded_names)
            # Fallback to IMAGE batching for workflows that don't use ReferenceLatent chaining.
            if not expanded:
                prompt[node_id]["inputs"]["_stimma_images"] = json.dumps(uploaded_names)
            logger.warning(
                "Node %s StimmaImagesParam uploaded=%d first=%s expanded_ref_chain=%s",
                node_id,
                len(uploaded_names),
                uploaded_names[0] if uploaded_names else None,
                expanded,
            )
            continue

        if class_type == "StimmaVideoParam":
            is_required = bool(node.get("inputs", {}).get("required", True))
            max_items = 1
            consumed = video_values[video_cursor:video_cursor + max_items]
            video_cursor += len(consumed)
            logger.warning(
                "Node %s StimmaVideoParam consume: requested=%d consumed=%d cursor=%d",
                node_id,
                max_items,
                len(consumed),
                video_cursor,
            )

            if not consumed:
                if is_required:
                    raise RuntimeError("Missing required input_videos (expected at least 1 video)")
                unprovided_node_ids.append(node_id)
                continue

            uploaded_name = await _download_and_upload_video(consumed[0], context, instance)
            prompt[node_id]["inputs"][data_field] = uploaded_name
            continue

        if class_type == "StimmaVideosParam":
            min_items = int(node.get("inputs", {}).get("min_videos", 1))
            max_items = int(node.get("inputs", {}).get("max_videos", 3))
            consumed = video_values[video_cursor:video_cursor + max_items]
            video_cursor += len(consumed)
            logger.warning(
                "Node %s StimmaVideosParam consume: min=%d max=%d consumed=%d cursor=%d",
                node_id,
                min_items,
                max_items,
                len(consumed),
                video_cursor,
            )

            if len(consumed) < min_items:
                if min_items == 0:
                    unprovided_node_ids.append(node_id)
                    continue
                raise RuntimeError(
                    f"Missing required input_videos (expected at least {min_items} videos)"
                )

            uploaded_names = []
            for asset_id in consumed:
                uploaded_names.append(await _download_and_upload_video(asset_id, context, instance))
            prompt[node_id]["inputs"][data_field] = uploaded_names[0]
            if len(uploaded_names) > 1:
                logger.warning(
                    "StimmaVideosParam consumed %d videos but only the first can be injected; "
                    "multi-video chaining must be handled in the workflow graph",
                    len(uploaded_names),
                )
            continue

        if class_type == "StimmaAudioParam":
            is_required = bool(node.get("inputs", {}).get("required", True))
            consumed = audio_values[audio_cursor:audio_cursor + 1]
            audio_cursor += len(consumed)
            logger.warning(
                "Node %s StimmaAudioParam consume: consumed=%d cursor=%d required=%s",
                node_id,
                len(consumed),
                audio_cursor,
                is_required,
            )

            if not consumed:
                if is_required:
                    raise RuntimeError("Missing required input_audios (expected at least 1 audio file)")
                unprovided_node_ids.append(node_id)
                continue

            uploaded_name = await _download_and_upload_audio(consumed[0], context, instance)
            prompt[node_id]["inputs"][data_field] = uploaded_name
            continue

        if class_type == "StimmaKeyframesParam":
            items = input_data.get(node.get("name", "")) or []
            if not isinstance(items, list):
                items = [items]
            wire = []
            for item in items:
                if not isinstance(item, dict) or not item.get("media"):
                    raise RuntimeError("Each keyframe needs a media file and an `at` time in seconds")
                entry = {
                    # Stills and videos share ComfyUI's input upload; the node
                    # tells them apart when it loads the file.
                    "file": await _download_and_upload_video(item["media"], context, instance),
                    "at": float(item.get("at") or 0.0),
                }
                for key in ("from", "length"):
                    if item.get(key) is not None:
                        entry[key] = float(item[key])
                companions = []
                for original in getattr(context, "input_sidecars", {}).get(item["media"], []):
                    companion = dict(original)
                    if companion.get("status") != "unavailable":
                        try:
                            raw = await context.assets.download(companion["asset_id"])
                            if companion.get("sha256") and hashlib.sha256(raw).hexdigest() != companion["sha256"]:
                                raise ValueError("integrity_failed")
                            if companion.get("byte_size") is not None and len(raw) != companion["byte_size"]:
                                raise ValueError("integrity_failed")
                            with tempfile.NamedTemporaryFile(prefix=f"stimma_upload_{context.request_id}_", suffix=".bin") as saved:
                                saved.write(raw)
                                saved.flush()
                                companion["file"] = await instance.upload_file(saved.name)
                            _track_upload(context, companion["file"])
                        except (OSError, ValueError, RuntimeError, KeyError, aiohttp.ClientError) as exc:
                            companion.pop("file", None)
                            companion.update(status="unavailable", unavailable_reason="integrity_failed" if isinstance(exc, ValueError) else "provider_asset_missing")
                    companions.append(companion)
                if companions:
                    entry["sidecars"] = companions
                if item.get("sound"):
                    entry["sound"] = True
                if item.get("picture") is False:
                    entry["picture"] = False
                    entry["sound"] = True
                wire.append(entry)
            if not wire:
                unprovided_node_ids.append(node_id)
                continue
            prompt[node_id]["inputs"][data_field] = json.dumps(wire)
            continue

        if class_type == "StimmaSeedParam":
            field_name = node.get("name", "")
            value = input_data.get(field_name)
            if isinstance(value, int):
                prompt[node_id]["inputs"][data_field] = value
            elif value is not None:
                prompt[node_id]["inputs"][data_field] = int(value)
            else:
                prompt[node_id]["inputs"][data_field] = random.randint(0, 0xFFFFFFFF)

    # Always randomize seeds that weren't explicitly provided
    for node in workflow.field_nodes:
        node_id = node["node_id"]
        class_type = node["class_type"]
        if class_type != "StimmaSeedParam" or node_id not in prompt:
            continue
        field_name = node["name"]
        if input_data.get(field_name) is not None:
            continue  # Explicitly provided, already handled above
        data_field = _INPUT_DATA_FIELDS.get(class_type)
        if data_field:
            prompt[node_id]["inputs"][data_field] = random.randint(0, 0xFFFFFFFF)

    # Inject resolution inputs (width/height come from input_data, not per-node name)
    for node in workflow.field_nodes:
        node_id = node["node_id"]
        if node["class_type"] != "StimmaResolutionParam" or node_id not in prompt:
            continue
        width = input_data.get("width")
        if width is not None:
            prompt[node_id]["inputs"]["width"] = int(width)
        height = input_data.get("height")
        if height is not None:
            prompt[node_id]["inputs"]["height"] = int(height)

    return unprovided_node_ids


def _collect_children(prompt: Dict[str, Any]) -> Dict[str, List[str]]:
    """Build a forward adjacency list from node input links."""
    children: Dict[str, List[str]] = {}
    for nid, nd in prompt.items():
        for inp_val in nd.get("inputs", {}).values():
            if (
                isinstance(inp_val, list)
                and len(inp_val) == 2
                and isinstance(inp_val[0], str)
                and inp_val[0] in prompt
            ):
                children.setdefault(inp_val[0], []).append(nid)
    return children


def _find_path(prompt: Dict[str, Any], start: str, goal: str) -> Optional[List[str]]:
    """Find a directed path from start to goal using input-link edges."""
    if start == goal:
        return [start]

    children = _collect_children(prompt)
    queue: List[List[str]] = [[start]]
    seen = {start}
    while queue:
        path = queue.pop(0)
        cur = path[-1]
        for nxt in children.get(cur, []):
            if nxt in seen:
                continue
            seen.add(nxt)
            new_path = path + [nxt]
            if nxt == goal:
                return new_path
            queue.append(new_path)
    return None


def _next_generated_node_id(prompt: Dict[str, Any], used: set[str]) -> str:
    """Generate a fresh numeric node id for runtime prompt mutation."""
    max_numeric = 0
    for nid in list(prompt.keys()) + list(used):
        if nid.isdigit():
            max_numeric = max(max_numeric, int(nid))
    candidate = str(max_numeric + 1)
    while candidate in prompt or candidate in used:
        candidate = str(int(candidate) + 1)
    used.add(candidate)
    return candidate


def _capture_consumers(prompt: Dict[str, Any], source_node_id: str) -> List[tuple[str, str]]:
    """Return (node_id, input_name) pairs that consume source_node_id output."""
    refs: List[tuple[str, str]] = []
    for nid, nd in prompt.items():
        for inp_name, inp_val in nd.get("inputs", {}).items():
            if (
                isinstance(inp_val, list)
                and len(inp_val) == 2
                and isinstance(inp_val[0], str)
                and inp_val[0] == source_node_id
            ):
                refs.append((nid, inp_name))
    return refs


def _expand_stimma_images_reference_chains(
    prompt: Dict[str, Any],
    stimma_node_id: str,
    uploaded_names: List[str],
) -> bool:
    """Expand multi-image refs into chained ReferenceLatent nodes.

    This preserves historical Klein-style behavior where each extra reference image
    is encoded separately and appended via additional ReferenceLatent nodes, instead
    of relying on a batched IMAGE tensor.
    """
    if len(uploaded_names) <= 1 or stimma_node_id not in prompt:
        return False

    children = _collect_children(prompt)
    downstream = set()
    stack = [stimma_node_id]
    while stack:
        cur = stack.pop()
        for child in children.get(cur, []):
            if child in downstream:
                continue
            downstream.add(child)
            stack.append(child)

    vae_nodes = [
        nid for nid in downstream
        if prompt.get(nid, {}).get("class_type") == "VAEEncode"
    ]
    if not vae_nodes:
        return False

    used_ids: set[str] = set()
    any_expanded = False
    for vae_id in vae_nodes:
        ref_nodes = []
        for nid, nd in prompt.items():
            if nd.get("class_type") != "ReferenceLatent":
                continue
            latent_in = nd.get("inputs", {}).get("latent")
            if (
                isinstance(latent_in, list)
                and len(latent_in) == 2
                and latent_in[0] == vae_id
            ):
                ref_nodes.append(nid)
        if not ref_nodes:
            continue

        path = _find_path(prompt, stimma_node_id, vae_id)
        if not path:
            continue

        external_consumers = {
            ref_id: _capture_consumers(prompt, ref_id)
            for ref_id in ref_nodes
        }
        branch_tail = {ref_id: ref_id for ref_id in ref_nodes}

        for uploaded_name in uploaded_names[1:]:
            clone_map: Dict[str, str] = {}

            # Clone source input node with the extra uploaded image.
            new_source = _next_generated_node_id(prompt, used_ids)
            new_source_node = copy.deepcopy(prompt[stimma_node_id])
            new_source_node["inputs"]["image"] = uploaded_name
            new_source_node["inputs"].pop("_stimma_images", None)
            prompt[new_source] = new_source_node
            clone_map[stimma_node_id] = new_source

            # Clone transform path up to (and including) VAEEncode.
            for orig_id in path[1:]:
                if orig_id not in prompt:
                    clone_map = {}
                    break
                new_id = _next_generated_node_id(prompt, used_ids)
                cloned = copy.deepcopy(prompt[orig_id])
                for inp_name, inp_val in cloned.get("inputs", {}).items():
                    if (
                        isinstance(inp_val, list)
                        and len(inp_val) == 2
                        and isinstance(inp_val[0], str)
                        and inp_val[0] in clone_map
                    ):
                        cloned["inputs"][inp_name] = [clone_map[inp_val[0]], inp_val[1]]
                prompt[new_id] = cloned
                clone_map[orig_id] = new_id

            if vae_id not in clone_map:
                continue
            new_vae = clone_map[vae_id]

            # Append one ReferenceLatent per branch so refs are chained.
            for ref_id in ref_nodes:
                new_ref = _next_generated_node_id(prompt, used_ids)
                ref_clone = copy.deepcopy(prompt[ref_id])
                ref_clone["inputs"]["latent"] = [new_vae, 0]
                ref_clone["inputs"]["conditioning"] = [branch_tail[ref_id], 0]
                prompt[new_ref] = ref_clone
                branch_tail[ref_id] = new_ref

        for ref_id in ref_nodes:
            final_ref = branch_tail[ref_id]
            if final_ref == ref_id:
                continue
            for consumer_id, inp_name in external_consumers[ref_id]:
                if consumer_id not in prompt:
                    continue
                current = prompt[consumer_id]["inputs"].get(inp_name)
                if (
                    isinstance(current, list)
                    and len(current) == 2
                    and current[0] == ref_id
                ):
                    prompt[consumer_id]["inputs"][inp_name] = [final_ref, current[1]]

        any_expanded = True
        logger.warning(
            "Expanded StimmaImagesParam node %s into %d serial reference image branches via VAE node %s",
            stimma_node_id,
            len(uploaded_names),
            vae_id,
        )

    return any_expanded


async def _download_and_upload_image(
    asset_id: str,
    context: "ExecutionContext",
    instance,
) -> str:
    """Download an STP asset and upload it to ComfyUI's input directory."""
    candidates = asset_id if isinstance(asset_id, (list, tuple)) else [asset_id]
    last_err = None
    tried: List[str] = []

    for candidate in candidates:
        asset_ref = str(candidate)
        tried.append(asset_ref)
        image_data = None
        try:
            image_data = await context.assets.download(asset_ref)
        except FileNotFoundError as err:
            last_err = err
            local_path = Path(asset_ref).expanduser()
            if local_path.exists() and local_path.is_file():
                image_data = local_path.read_bytes()
            else:
                continue

        ext = Path(asset_ref).suffix or ".png"
        temp_path = os.path.join(
            tempfile.gettempdir(),
            f"stimma_upload_{context.request_id}_{os.urandom(4).hex()}{ext}",
        )

        try:
            with open(temp_path, "wb") as f:
                f.write(image_data)
            uploaded_name = await instance.upload_image(temp_path)
            _track_upload(context, uploaded_name)
            return uploaded_name
        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)

    if last_err is not None:
        raise FileNotFoundError(f"Asset not found for any candidate: {tried}") from last_err
    raise FileNotFoundError(f"No valid image input candidates: {tried}")


def _track_upload(context: "ExecutionContext", uploaded_name: str) -> None:
    """Record an uploaded input file for post-job cleanup."""
    files = getattr(context, "_stimma_uploaded_files", None)
    if files is not None:
        files.append(uploaded_name)


async def _download_and_upload_video(
    asset_id: str,
    context: "ExecutionContext",
    instance,
) -> str:
    """Download an STP video asset and upload it to ComfyUI."""
    candidates = asset_id if isinstance(asset_id, (list, tuple)) else [asset_id]
    last_err = None
    tried: List[str] = []

    for candidate in candidates:
        asset_ref = str(candidate)
        tried.append(asset_ref)
        video_data = None
        try:
            video_data = await context.assets.download(asset_ref)
        except FileNotFoundError as err:
            last_err = err
            local_path = Path(asset_ref).expanduser()
            if local_path.exists() and local_path.is_file():
                video_data = local_path.read_bytes()
            else:
                continue

        ext = Path(asset_ref).suffix or ".mp4"
        temp_path = os.path.join(
            tempfile.gettempdir(),
            f"stimma_upload_{context.request_id}_{os.urandom(4).hex()}{ext}",
        )

        try:
            with open(temp_path, "wb") as f:
                f.write(video_data)
            uploaded_name = await instance.upload_video(temp_path)
            _track_upload(context, uploaded_name)
            return uploaded_name
        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)

    if last_err is not None:
        raise FileNotFoundError(f"Asset not found for any candidate: {tried}") from last_err
    raise FileNotFoundError(f"No valid video input candidates: {tried}")


async def _download_and_upload_audio(
    asset_id: str,
    context: "ExecutionContext",
    instance,
) -> str:
    """Download an STP audio asset and upload it to ComfyUI."""
    candidates = asset_id if isinstance(asset_id, (list, tuple)) else [asset_id]
    last_err = None
    tried: List[str] = []

    for candidate in candidates:
        asset_ref = str(candidate)
        tried.append(asset_ref)
        audio_data = None
        try:
            audio_data = await context.assets.download(asset_ref)
        except FileNotFoundError as err:
            last_err = err
            local_path = Path(asset_ref).expanduser()
            if local_path.exists() and local_path.is_file():
                audio_data = local_path.read_bytes()
            else:
                continue

        ext = Path(asset_ref).suffix or ".wav"
        temp_path = os.path.join(
            tempfile.gettempdir(),
            f"stimma_upload_{context.request_id}_{os.urandom(4).hex()}{ext}",
        )

        try:
            with open(temp_path, "wb") as f:
                f.write(audio_data)
            uploaded_name = await instance.upload_audio(temp_path)
            _track_upload(context, uploaded_name)
            return uploaded_name
        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)

    if last_err is not None:
        raise FileNotFoundError(f"Asset not found for any candidate: {tried}") from last_err
    raise FileNotFoundError(f"No valid audio input candidates: {tried}")


def _inject_params(
    prompt: Dict[str, Any],
    workflow: "DiscoveredWorkflow",
    parameters: dict,
):
    """Inject parameter values into the prompt dict."""
    for node in workflow.param_nodes:
        node_id = node["node_id"]
        class_type = node["class_type"]

        if node_id not in prompt:
            continue

        field_name = node["name"]
        data_field = _PARAM_DATA_FIELDS.get(class_type)

        if not data_field:
            continue

        value = parameters.get(field_name)
        if value is None:
            continue

        # Type coercion
        if class_type == "StimmaIntParam":
            value = int(value)
        elif class_type == "StimmaFloatParam":
            value = float(value)
        elif class_type == "StimmaBoolParam":
            value = bool(value)

        prompt[node_id]["inputs"][data_field] = value


def _hydrate_missing_widget_defaults(
    prompt: Dict[str, Any], object_info: Dict[str, Any]
) -> None:
    """Fill defaults for required widgets added after a workflow was saved.

    ComfyUI validates every member of ``input.required`` even when its node
    implementation declares a default. Older workflow JSON cannot contain
    widgets that did not exist when it was saved, so use the live node schema
    to add only safe literal defaults immediately before queueing.
    """
    for node_id, node in prompt.items():
        inputs = node.setdefault("inputs", {})
        node_info = object_info.get(node.get("class_type"), {})
        required = node_info.get("input", {}).get("required", {})
        for input_name, input_spec in required.items():
            if input_name in inputs or not isinstance(input_spec, (list, tuple)):
                continue

            default = None
            has_default = False
            if len(input_spec) > 1 and isinstance(input_spec[1], dict):
                if "default" in input_spec[1]:
                    default = input_spec[1]["default"]
                    has_default = True
            input_type = input_spec[0] if input_spec else None
            if not has_default and isinstance(input_type, (list, tuple)) and input_type:
                default = input_type[0]
                has_default = True

            if has_default:
                inputs[input_name] = default
                logger.info(
                    "Hydrated missing widget default %s.%s on node %s",
                    node.get("class_type"), input_name, node_id,
                )


def _inject_checkpoints(
    prompt: Dict[str, Any],
    workflow: "DiscoveredWorkflow",
    parameters: dict,
    provider: "StimmaPluginProvider",
):
    """Inject checkpoint selections into StimmaCheckpointLoader nodes."""
    for ckpt_node in workflow.checkpoint_nodes:
        node_id = ckpt_node["node_id"]
        field_name = ckpt_node.get("name", "checkpoint")

        if node_id not in prompt:
            logger.warning(f"  Checkpoint node {node_id} not found in prompt")
            continue

        # Even when the client omits an optional parameter, canonicalize the
        # workflow's saved default to the exact separator ComfyUI advertises.
        selected = parameters.get(
            field_name, prompt[node_id]["inputs"].get("ckpt_name")
        )
        if selected is None:
            continue

        from .discovery import _resolve_model_combo_value
        from .tool_builder import _get_checkpoint_list

        available = _get_checkpoint_list(provider.object_info)
        resolved, _ = _resolve_model_combo_value(selected, available)
        selected = resolved if resolved is not None else selected
        prompt[node_id]["inputs"]["ckpt_name"] = selected
        logger.info(f"Injected checkpoint {selected!r} into node {node_id}")


def _inject_loras(
    prompt: Dict[str, Any],
    workflow: "DiscoveredWorkflow",
    parameters: dict,
    provider: "StimmaPluginProvider",
):
    """Inject LoRA selections into StimmaLoraLoader/StimmaPairedLoraLoader slots."""
    for lora_node in workflow.lora_nodes:
        node_id = lora_node["node_id"]
        class_type = lora_node.get("class_type", "StimmaLoraLoader")
        field_name = lora_node["name"]

        loras_raw = parameters.get(field_name, [])
        logger.info(f"LoRA node {node_id} ({class_type}): "
                     f"field={field_name!r}, loras_raw={loras_raw!r}")

        if node_id not in prompt:
            logger.warning(f"  LoRA node {node_id} not found in prompt — was it stripped?")
            continue

        if class_type == "StimmaPairedLoraLoader":
            _inject_paired_loras(prompt, node_id, loras_raw, provider)
        else:
            _inject_standard_loras(prompt, node_id, loras_raw, provider)


def _inject_standard_loras(
    prompt: Dict[str, Any],
    node_id: str,
    loras_raw: list,
    provider: "StimmaPluginProvider",
):
    """Fill StimmaLoraLoader slots with selected LoRAs."""
    for i in range(1, 11):
        prompt[node_id]["inputs"][f"lora_{i}"] = "None"
        prompt[node_id]["inputs"][f"strength_{i}"] = 1.0
    from .discovery import _resolve_model_combo_value
    from .tool_builder import _get_lora_list

    available = _get_lora_list(provider.object_info)
    for i, entry in enumerate(loras_raw[:10], 1):
        lora_path = entry.get("path") or entry.get("lora") or entry.get("name", "")
        weight = entry.get("weight", 1.0)
        if lora_path:
            resolved, _ = _resolve_model_combo_value(lora_path, available)
            if resolved is not None:
                lora_path = resolved
            prompt[node_id]["inputs"][f"lora_{i}"] = lora_path
            prompt[node_id]["inputs"][f"strength_{i}"] = weight
            logger.info(f"  Filled slot {i}: {lora_path} @ {weight}")


def _inject_paired_loras(
    prompt: Dict[str, Any],
    node_id: str,
    loras_raw: list,
    provider: "StimmaPluginProvider",
):
    """Fill StimmaPairedLoraLoader slots with paired LoRA high/low variants.

    The client sends {"path": "<display_name>", "weight": 1.0}. We rebuild
    the pairing map to find the actual high/low filenames.
    """
    from .tool_builder import _get_lora_list, _find_lora_pair, _match_lora_filter

    # Build pairing map: display_name → (high, low)
    path_filter = prompt[node_id]["inputs"].get("path_filter", "")
    all_loras = _get_lora_list(provider.object_info)
    if path_filter:
        filtered = [l for l in all_loras if _match_lora_filter(l, path_filter)]
    else:
        filtered = list(all_loras)

    pair_map = {}
    for name in filtered:
        pair = _find_lora_pair(name, all_loras)
        if pair:
            pair_map[pair["display"]] = pair

    # Clear all slots
    for i in range(1, 11):
        prompt[node_id]["inputs"][f"lora_{i}"] = "None"
        prompt[node_id]["inputs"][f"lora_low_{i}"] = "None"
        prompt[node_id]["inputs"][f"strength_{i}"] = 1.0

    # Fill slots from selections
    for i, entry in enumerate(loras_raw[:10], 1):
        display_name = entry.get("path") or entry.get("lora") or entry.get("name", "")
        weight = entry.get("weight", 1.0)
        if not display_name:
            continue

        normalized_display = display_name.replace("\\", "/").casefold()
        pair = next(
            (candidate for key, candidate in pair_map.items()
             if key.replace("\\", "/").casefold() == normalized_display),
            None,
        )
        if pair:
            prompt[node_id]["inputs"][f"lora_{i}"] = pair["high"]
            prompt[node_id]["inputs"][f"lora_low_{i}"] = pair["low"]
            prompt[node_id]["inputs"][f"strength_{i}"] = weight
            logger.info(f"  Filled paired slot {i}: {pair['high']} / {pair['low']} @ {weight}")
        else:
            # Fallback: use as-is for both (may not match, but log warning)
            logger.warning(f"  No pair found for display_name={display_name!r}, using as-is")
            prompt[node_id]["inputs"][f"lora_{i}"] = display_name
            prompt[node_id]["inputs"][f"lora_low_{i}"] = display_name
            prompt[node_id]["inputs"][f"strength_{i}"] = weight


def _is_input_required(
    class_type: str,
    input_name: str,
    object_info: Dict[str, Any],
) -> bool:
    """Check if a node input is required according to object_info.

    Returns True if the input is in the 'required' section (or unknown).
    """
    # Comfy's Autogrow sockets are represented as dotted concrete names in a
    # saved/API prompt, while object_info describes only the optional group.
    # Treat H3's expanded reference sockets as optional or one absent slot would
    # cascade-remove the conditioning node and the whole generation.
    if class_type == "MiniMaxH3ReferenceToVideo" and input_name.startswith(
        ("ref_images.", "ref_videos.", "ref_video_audios.", "ref_audios.")
    ):
        return False
    node_info = object_info.get(class_type, {})
    input_def = node_info.get("input", {})

    if input_name in input_def.get("optional", {}):
        return False
    # Required V3 Autogrow groups may still have optional members beyond their
    # minimum (MOSS editing needs image 1, but images 2+ are optional).
    group, separator, member = input_name.partition(".")
    if separator:
        # A member of an optional Autogrow group (FLUX.3's ReferenceMultiLatent
        # images.imageN) is optional whatever the template's minimum.
        spec = input_def.get("optional", {}).get(group, [])
        if spec and spec[0] == "COMFY_AUTOGROW_V3":
            return False
        for category in ("required", "optional"):
            spec = input_def.get(category, {}).get(group, [])
            if len(spec) < 2 or spec[0] != "COMFY_AUTOGROW_V3":
                continue
            template = spec[1].get("template", {})
            names = template.get("names", [])
            minimum = template.get("min", 1)
            if member in names:
                return names.index(member) < minimum
            prefix = template.get("prefix")
            if prefix and member.startswith(prefix):
                suffix = member[len(prefix):]
                if suffix.isdigit() and 0 <= int(suffix) < template.get("max", 100):
                    return int(suffix) < minimum
    # If in required, or if we can't determine, assume required
    return True


# Guide nodes that degrade to identity (pass-through) when an optional guide
# input is absent, instead of being cascade-removed. This lets a workflow keep
# an optional conditioning guide (e.g. an end frame for first-last-frame video)
# wired into the critical path: when the guide media isn't provided, the node is
# bypassed and its main inputs flow straight to its outputs.
#
# {class_type: {guide_input_name: [(output_slot, passthrough_input_name[, chase_class]), ...]}}
# When guide_input_name's source is stripped, each consumer of output_slot is
# rewired to the source of passthrough_input_name.
#
# The optional third element handles a guide whose effect is split across two
# nodes: when the passthrough source is a node of `chase_class`, we rewire past
# it to ITS same-named input and drop it too (if nothing else uses it). That is
# what makes a guide-specific LoRA optional — bypassing the guide node alone
# would leave the LoRA applied to every generation that didn't use the guide.
_BYPASS_ON_MISSING_GUIDE: Dict[str, Dict[str, List[tuple]]] = {
    # LTXVAddGuide(positive, negative, vae, latent, image, ...) -> (positive, negative, latent).
    # With no guide image it is identity over (positive, negative, latent).
    "LTXVAddGuide": {"image": [(0, "positive"), (1, "negative"), (2, "latent")]},
    # LTXVReferenceAudio(model, positive, negative, reference_audio, audio_vae, ...)
    # -> (model, positive, negative). With no reference clip it is identity over
    # all three — and its ID-LoRA has to come off the model chain with it, since
    # that LoRA is trained for reference-driven talking heads and would otherwise
    # skew every ordinary generation.
    "LTXVReferenceAudio": {
        "reference_audio": [
            (0, "model", "LoraLoaderModelOnly"), (1, "positive"), (2, "negative"),
        ]
    },
}


def _bypass_guide_node(
    prompt: Dict[str, Any], node_id: str, mapping: List[tuple],
) -> bool:
    """Rewire consumers of node_id's outputs to its pass-through input sources, then drop it.

    Returns False (and changes nothing) if a pass-through source is unavailable,
    so the caller can fall back to cascade removal.
    """
    inputs = prompt[node_id].get("inputs", {})
    rewire = {}
    chased: List[str] = []
    for entry in mapping:
        out_slot, in_name = entry[0], entry[1]
        chase_class = entry[2] if len(entry) > 2 else None
        src = inputs.get(in_name)
        if not (isinstance(src, list) and len(src) == 2):
            return False  # no clean pass-through source — let the caller cascade-remove
        if chase_class and prompt.get(src[0], {}).get("class_type") == chase_class:
            # The passthrough runs through a node that belongs to this guide
            # (e.g. its LoRA). Skip past it to its own same-named input.
            upstream = prompt[src[0]].get("inputs", {}).get(in_name)
            if not (isinstance(upstream, list) and len(upstream) == 2):
                return False
            chased.append(src[0])
            src = upstream
        rewire[out_slot] = src
    for other_id, other in prompt.items():
        if other_id == node_id:
            continue
        for k, v in other.get("inputs", {}).items():
            if isinstance(v, list) and len(v) == 2 and v[0] == node_id and v[1] in rewire:
                other["inputs"][k] = rewire[v[1]]
    del prompt[node_id]

    # Drop each chased-through node once nothing references it. A shared node
    # (say a LoRA the rest of the graph also uses) keeps its other consumers and
    # stays put — only a guide-private one disappears.
    for chased_id in chased:
        if chased_id not in prompt:
            continue
        still_used = any(
            isinstance(v, list) and len(v) == 2 and v[0] == chased_id
            for other_id, other in prompt.items() if other_id != chased_id
            for v in other.get("inputs", {}).values()
        )
        if still_used:
            logger.info(
                f"Keeping '{prompt[chased_id].get('class_type')}' (#{chased_id}) — "
                "bypassed guide chased through it, but other nodes still use it"
            )
            continue
        logger.info(
            f"Dropping '{prompt[chased_id].get('class_type')}' (#{chased_id}) — "
            "belongs to the bypassed guide"
        )
        del prompt[chased_id]
    return True


def _strip_unprovided_input_chains(
    prompt: Dict[str, Any],
    unprovided_node_ids: List[str],
    object_info: Dict[str, Any],
) -> None:
    """Remove unprovided optional input nodes and cascade-remove dependents.

    For each node that references a removed node:
    - If the node is a registered guide node and the missing input is its guide
      input → bypass it (pass main inputs through to outputs) instead of removing
    - If the referencing input is required (per object_info) → cascade-remove
    - If the referencing input is optional → just delete that input entry

    Repeats until stable (no more removals).
    """
    removed = set(unprovided_node_ids)

    # Remove the unprovided Stimma input nodes themselves
    for nid in unprovided_node_ids:
        if nid in prompt:
            ct = prompt[nid].get("class_type", "?")
            logger.info(f"Stripping unprovided optional input '{ct}' (#{nid})")
            del prompt[nid]

    # Cascade: remove nodes whose required inputs reference removed nodes
    changed = True
    while changed:
        changed = False
        for nid in list(prompt.keys()):
            nd = prompt[nid]
            ct = nd.get("class_type", "")
            inputs = nd.get("inputs", {})

            for inp_name, inp_val in list(inputs.items()):
                # Check if this input is a link to a removed node
                if not (isinstance(inp_val, list) and len(inp_val) == 2
                        and isinstance(inp_val[0], str)):
                    continue
                if inp_val[0] not in removed:
                    continue

                # This input references a removed node
                if _is_input_required(ct, inp_name, object_info):
                    # Guide node whose optional guide input vanished → bypass
                    # (pass through) rather than cascade-remove the pipeline.
                    bypass_map = _BYPASS_ON_MISSING_GUIDE.get(ct, {})
                    if inp_name in bypass_map and _bypass_guide_node(
                        prompt, nid, bypass_map[inp_name]
                    ):
                        logger.info(
                            f"Bypassing guide node '{ct}' (#{nid}) — guide input "
                            f"'{inp_name}' not provided; passing inputs through"
                        )
                        removed.add(nid)
                        changed = True
                        break
                    # Required input → cascade: remove this node too
                    logger.info(
                        f"Cascade-removing '{ct}' (#{nid}) — "
                        f"required input '{inp_name}' references removed node #{inp_val[0]}"
                    )
                    removed.add(nid)
                    del prompt[nid]
                    changed = True
                    break  # node deleted, move on
                else:
                    # Optional input → just remove the reference
                    logger.info(
                        f"Removing optional input '{inp_name}' from '{ct}' (#{nid}) — "
                        f"references removed node #{inp_val[0]}"
                    )
                    del inputs[inp_name]


def _inject_output_dir(
    prompt: Dict[str, Any],
    workflow: "DiscoveredWorkflow",
    output_dir: str,
    object_info=None,
):
    """Give each publishing/preparation node a private per-execution directory."""
    for node in workflow.output_nodes:
        node_id = node["node_id"]
        if node_id in prompt:
            prompt[node_id]["inputs"]["_stimma_output_dir"] = str(Path(output_dir) / node_id)
    for node_id, node in prompt.items():
        info = (object_info or {}).get(node.get("class_type"), {})
        optional = info.get("input", {}).get("optional", {})
        if "_stimma_output_dir" in optional:
            node["inputs"]["_stimma_output_dir"] = str(Path(output_dir) / node_id)



def _schedule_ws_close(ws) -> None:
    """Close a monitoring websocket + its session without blocking the caller.

    The graceful aiohttp close handshake can wait hundreds of ms on ComfyUI's
    post-execution event loop. We don't need a clean close — fire it off as a
    background task so the result path returns immediately.
    """
    async def _close():
        try:
            await ws.close()
        except Exception:
            pass
        session = getattr(ws, "_session", None)
        if session is not None:
            try:
                await session.close()
            except Exception:
                pass

    try:
        asyncio.create_task(_close())
    except RuntimeError:
        # No running loop (shouldn't happen in the provider) — best effort.
        pass


async def _monitor_execution(ws, prompt_id: str, context: "ExecutionContext"):
    """Monitor ComfyUI execution progress via websocket."""
    import aiohttp

    # Throttle progress forwarding. ComfyUI emits progress dozens of times per
    # second; forwarding every one (each an awaited ws send to the client) lets
    # the monitor fall behind, so a backlog of progress messages sits in the
    # receive buffer ahead of the completion signal — delaying when we see the
    # job finish by hundreds of ms after the GPU is actually done. Coalescing to
    # ~10/s keeps the monitor current so completion is detected immediately.
    _last_progress_t = 0.0
    _PROGRESS_MIN_INTERVAL = 0.1

    # Live sampler preview frames arrive on this same socket as binary
    # messages when ComfyUI's preview method is enabled. Forward them as STP
    # progress previews, throttled independently of numeric progress. Frames
    # are only forwarded once our prompt is confirmed executing — this socket
    # is per-client, but a queued prompt of ours behind another of our own
    # prompts must not adopt the wrong frames.
    #
    # Video jobs: the animated previewer (video_preview.py) in the EXECUTING
    # instance sends looping WebPs on this same socket as a custom binary
    # event; once one arrives, the animation supersedes the single-frame
    # JPEGs entirely. (The previewer may run in a different process than this
    # server — the socket is the only reliable delivery path.)
    from .video_preview import STIMMA_VIDEO_PREVIEW_EVENT

    _last_preview_t = 0.0
    _PREVIEW_MIN_INTERVAL = 0.2
    _last_progress_value = 0.1
    _video_mode = False
    _last_video_t = 0.0
    # If the animated source stops (its previewer hit an error, or a later
    # sampler pass emits 4D latents), fall back to single-frame previews
    # instead of freezing on the last animation for the rest of the run.
    _VIDEO_MODE_TIMEOUT = 20.0
    _prompt_executing = False
    # Previews flag is derived per-context by the executor entry point; this
    # function is its own scope, so derive it the same way here (it was
    # referenced below without a definition -> NameError on every preview
    # frame, which failed the whole job).
    _previews_enabled = getattr(context, "preview_frames", True)

    async for message in ws:
        if message.type == aiohttp.WSMsgType.TEXT:
            data = json.loads(message.data)
            msg_type = data.get("type", "")

            if msg_type == "progress":
                prog_data = data.get("data", {})
                if prog_data.get("prompt_id") == prompt_id:
                    _prompt_executing = True
                    value = prog_data.get("value", 0)
                    max_val = prog_data.get("max", 1)
                    now = time.time()
                    # Always forward the terminal tick; throttle the rest.
                    if max_val > 0 and (
                        value >= max_val or now - _last_progress_t >= _PROGRESS_MIN_INTERVAL
                    ):
                        _last_progress_t = now
                        # Map ComfyUI progress (0-max) to our range (0.1-0.9).
                        # Monotonic: multi-sampler pipelines (e.g. LTX base +
                        # refiner) restart per-node progress; a bar that jumps
                        # backwards reads as broken, so hold the high-water
                        # mark instead.
                        progress = max(
                            0.1 + (value / max_val) * 0.8, _last_progress_value
                        )
                        _last_progress_value = progress
                        try:
                            from .manage import jobs as _mjobs
                            _mjobs.progress(prompt_id, progress)
                        except Exception:
                            pass
                        # Update the manager snapshot before forwarding the STP
                        # event that tells the host iframe to refresh it.
                        await context.report_progress(progress)

            elif msg_type == "execution_success":
                if data.get("data", {}).get("prompt_id") == prompt_id:
                    # ComfyUI signals success here, ~0.5s before the queue-idle
                    # "executing: null" — and the output file is already written
                    # by this point, so we can proceed to capture immediately.
                    logger.info(f"Execution complete for prompt {prompt_id}")
                    return

            elif msg_type == "executing":
                exec_data = data.get("data", {})
                if exec_data.get("prompt_id") == prompt_id:
                    if exec_data.get("node") is None:
                        # Fallback completion signal (queue went idle).
                        logger.info(f"Execution complete for prompt {prompt_id}")
                        return
                    _prompt_executing = True

            elif msg_type == "execution_error":
                err_data = data.get("data", {})
                if err_data.get("prompt_id") == prompt_id:
                    error_msg = err_data.get("exception_message", "Unknown error")
                    node_type = err_data.get("node_type", "")
                    traceback_lines = err_data.get("traceback", [])
                    # Log full traceback for debugging
                    if traceback_lines:
                        logger.error(
                            "ComfyUI traceback for prompt %s:\n%s",
                            prompt_id,
                            "".join(traceback_lines),
                        )
                    label = f"[{node_type}] " if node_type else ""
                    raise _ExecutionError(f"ComfyUI execution error: {label}{error_msg}")

            elif msg_type == "execution_interrupted":
                int_data = data.get("data", {})
                if not int_data or int_data.get("prompt_id") == prompt_id:
                    raise RuntimeError(
                        f"ComfyUI execution interrupted for prompt {prompt_id}"
                    )

        elif message.type == aiohttp.WSMsgType.BINARY:
            # ComfyUI binary event: 4-byte big-endian event type, then payload.
            # PREVIEW_IMAGE (1): 4-byte image format (1=JPEG, 2=PNG) + image bytes.
            # PREVIEW_IMAGE_WITH_METADATA (4): 4-byte JSON length + JSON
            # (carries "image_type" mime) + image bytes.
            # Defense in depth: if previews are off we asked ComfyUI not to
            # produce them, but never forward frames that arrive anyway.
            if not _prompt_executing or not _previews_enabled:
                continue
            raw = message.data
            if len(raw) < 8:
                continue
            event_type = int.from_bytes(raw[0:4], "big")
            if event_type == STIMMA_VIDEO_PREVIEW_EVENT:
                # Animated WebP from our previewer in the executing instance.
                # Already throttled at the source; supersedes single-frame
                # previews for this job.
                _video_mode = True
                _last_video_t = time.time()
                await context.report_progress(
                    _last_progress_value, preview=("image/webp", raw[4:])
                )
                continue
            mime = None
            image_bytes = None
            if event_type == 1:  # PREVIEW_IMAGE
                img_format = int.from_bytes(raw[4:8], "big")
                mime = "image/png" if img_format == 2 else "image/jpeg"
                image_bytes = raw[8:]
            elif event_type == 4:  # PREVIEW_IMAGE_WITH_METADATA
                meta_len = int.from_bytes(raw[4:8], "big")
                if 0 < meta_len <= len(raw) - 8:
                    try:
                        metadata = json.loads(raw[8:8 + meta_len])
                        mime = metadata.get("image_type") or "image/jpeg"
                    except (ValueError, UnicodeDecodeError):
                        mime = "image/jpeg"
                    image_bytes = raw[8 + meta_len:]
            if _video_mode and time.time() - _last_video_t > _VIDEO_MODE_TIMEOUT:
                logger.info("animated previews stopped; falling back to single frames")
                _video_mode = False
            if image_bytes and not _video_mode:
                now = time.time()
                if now - _last_preview_t >= _PREVIEW_MIN_INTERVAL:
                    _last_preview_t = now
                    await context.report_progress(
                        _last_progress_value, preview=(mime, image_bytes)
                    )

        elif message.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
            raise RuntimeError(
                f"ComfyUI websocket closed unexpectedly while monitoring prompt {prompt_id}"
            )


async def _capture_output(
    output_dir: str,
    prompt: Dict[str, Any],
    context: "ExecutionContext",
    instance,
    prompt_id: str,
    expected_output_node_ids: Optional[List[str]] = None,
) -> dict:
    """Capture output files from the temp directory and upload to STP assets."""
    root = Path(output_dir)
    assets, usage, owned = [], [], set()
    for path in sorted(root.rglob("*.manifest.json")):
        manifest = json.loads(await asyncio.to_thread(path.read_text))
        usage.extend(manifest.get("input_usage", []))
        for source in manifest.get("assets", []):
            primary = (path.parent / source["file"]).resolve()
            if not primary.is_relative_to(root.resolve()):
                raise ValueError("Output manifest escapes execution directory")
            owned.add(primary)
            asset = {k: v for k, v in source.items() if k not in ("file", "sidecars")}
            asset["asset_id"] = await context.assets.upload(await asyncio.to_thread(primary.read_bytes), primary.suffix)
            if getattr(getattr(context, "_provider", None), "host_wants_media_sidecars", False):
                companions = []
                for original in source.get("sidecars", []):
                    companion = {k: v for k, v in original.items() if k != "file"}
                    if original.get("status") != "unavailable":
                        try:
                            raw_path = (path.parent / original["file"]).resolve()
                            if not raw_path.is_relative_to(root.resolve()):
                                raise ValueError("Companion path escapes execution directory")
                            raw = await asyncio.to_thread(raw_path.read_bytes)
                            companion["asset_id"] = await context.assets.upload(raw, raw_path.suffix)
                        except (OSError, ValueError, RuntimeError, aiohttp.ClientError):
                            companion.update(status="unavailable", unavailable_reason="capture_failed")
                    companions.append(companion)
                if companions:
                    asset["sidecars"] = companions
            assets.append(asset)
    for path in sorted(root.rglob("stimma_output_*")):
        if not path.is_file() or path.resolve() in owned or ".manifest." in path.name or ".state_" in path.name:
            continue
        kind = "video" if path.suffix.lower() in (".mp4", ".webm", ".mov") else "audio" if path.suffix.lower() in (".wav", ".mp3", ".ogg") else "image"
        assets.append({"asset_id": await context.assets.upload(await asyncio.to_thread(path.read_bytes), path.suffix), "type": kind, "role": "primary"})
    if not assets:
        return await _capture_from_history(instance, prompt_id, context, expected_output_node_ids or [])
    # Existing single-output helper callers also receive the ergonomic alias.
    result = {"assets": assets, "input_usage": usage}
    if len(assets) == 1:
        result["asset_id"] = assets[0]["asset_id"]
    return result


async def _capture_from_history(
    instance,
    prompt_id: str,
    context: "ExecutionContext",
    expected_output_node_ids: Optional[List[str]] = None,
) -> dict:
    """Fallback: capture output from ComfyUI history (for non-Stimma output nodes)."""
    history = await instance.get_history(prompt_id)
    logger.debug(f"History keys for {prompt_id}: {list(history.keys()) if isinstance(history, dict) else type(history)}")

    if prompt_id not in history:
        raise RuntimeError(f"No output found for prompt {prompt_id}")

    prompt_history = history[prompt_id]
    outputs = prompt_history.get("outputs", {})
    status = prompt_history.get("status", {})
    logger.info(
        f"History output node IDs: {list(outputs.keys())}, "
        f"status: {status}"
    )

    assets, usage = [], []
    async def fetch(info):
        params = {k: info[k] for k in ("filename", "type", "subfolder") if info.get(k)}
        params.setdefault("type", "output")
        async with aiohttp.ClientSession(auto_decompress=False) as session:
            async with session.get(f"http://{instance.addr}/view", params=params) as resp:
                if resp.status != 200:
                    raise RuntimeError(f"Output fetch failed: HTTP {resp.status}")
                return await resp.read()

    for node_id, output in outputs.items():
        manifests = output.get("stimma_manifests", [])
        if manifests:
            for manifest_info in manifests:
                manifest = json.loads(await fetch(manifest_info))
                usage.extend(manifest.get("input_usage", []))
                for original in manifest.get("assets", []):
                    info = {**manifest_info, "filename": original["file"]}
                    raw = await fetch(info)
                    asset = {k: v for k, v in original.items() if k not in ("file", "sidecars")}
                    asset["asset_id"] = await context.assets.upload(raw, Path(original["file"]).suffix)
                    if getattr(getattr(context, "_provider", None), "host_wants_media_sidecars", False):
                        companions = []
                        for record in original.get("sidecars", []):
                            entry = {k: v for k, v in record.items() if k != "file"}
                            if entry.get("status") != "unavailable":
                                try:
                                    raw = await fetch({**manifest_info, "filename": record["file"]})
                                    entry["asset_id"] = await context.assets.upload(raw, Path(record["file"]).suffix)
                                except (OSError, ValueError, RuntimeError, KeyError, aiohttp.ClientError):
                                    entry.update(status="unavailable", unavailable_reason="capture_failed")
                            companions.append(entry)
                        asset["sidecars"] = companions
                    assets.append(asset)
            continue
        for key, kind in (("images", "image"), ("videos", "video"), ("gifs", "video"), ("audio", "audio")):
            for info in output.get(key, []):
                if info.get("filename"):
                    raw = await fetch(info)
                    assets.append({"asset_id": await context.assets.upload(raw, Path(info["filename"]).suffix),
                                   "type": kind, "role": "primary"})
    if assets:
        result = {"assets": assets, "input_usage": usage}
        if len(assets) == 1:
            result["asset_id"] = assets[0]["asset_id"]
        return result

    # Check history status messages for error details before giving up
    status_messages = status.get("messages", [])
    for msg_type, msg_data in status_messages:
        if msg_type == "execution_error" and isinstance(msg_data, dict):
            node_type = msg_data.get("node_type", "")
            error_msg = msg_data.get("exception_message", "")
            traceback_lines = msg_data.get("traceback", [])
            if traceback_lines:
                logger.error(
                    "ComfyUI traceback (from history) for prompt %s:\n%s",
                    prompt_id,
                    "".join(traceback_lines),
                )
            label = f"[{node_type}] " if node_type else ""
            raise RuntimeError(f"ComfyUI execution error: {label}{error_msg}")

    # Generic fallback with whatever diagnostic info we have
    status_str = status.get("status_str", "unknown")
    n_output_nodes = len(outputs)
    expected_output_node_ids = expected_output_node_ids or []
    expected_str = ",".join(expected_output_node_ids) if expected_output_node_ids else "none"
    raise RuntimeError(
        f"Workflow produced no output files (status={status_str}, "
        f"output nodes={n_output_nodes}, expected_stimma_output_nodes={expected_str}). "
        f"Check that your workflow has a StimmaImageOutput, StimmaVideoOutput, or StimmaAudioOutput node."
    )
