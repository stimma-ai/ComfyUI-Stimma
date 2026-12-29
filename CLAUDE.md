# ComfyUI-Stimma

A ComfyUI plugin that exposes ComfyUI workflows as Stimma tools via the Stimma Tools Protocol (STP).

## What This Project Does

Users save ComfyUI workflows containing special Stimma nodes (fields, params, outputs, LoRAs, layout). This plugin discovers those workflows, builds tool descriptors from the Stimma nodes, and serves them over a JSON-RPC WebSocket so the Stimma UI can execute them remotely.

## Repository Layout

```
ComfyUI-Stimma/
  __init__.py          # Entry point — exports NODE_CLASS_MAPPINGS, hooks STP server into ComfyUI
  nodes/               # Custom ComfyUI node definitions
    tool_info.py       #   StimmaToolInfo — metadata (slug, task_types, display_name)
    fields.py          #   StimmaPromptParam, StimmaImageParam, StimmaVideoParam, etc.
    params.py          #   StimmaIntParam, StimmaFloatParam, StimmaStringParam, etc.
    loras.py           #   StimmaLoraLoader, StimmaPairedLoraLoader
    outputs.py         #   StimmaImageOutput, StimmaVideoOutput
    layout.py          #   StimmaLayoutGroup
  stp_server/          # STP server implementation
    config.py          #   Config dataclasses, YAML loading
    startup.py         #   Hooks routes into ComfyUI's aiohttp app
    transport.py       #   ComfyUITransport — wraps ComfyUI's existing aiohttp server
    provider.py        #   StimmaPluginProvider — subclass of stimma_tools_protocol.Provider
    discovery.py       #   Scans workflow JSON files for Stimma nodes
    tool_builder.py    #   Converts DiscoveredWorkflow → Tool objects
    executor.py        #   Injects params/fields/loras into workflow, queues on ComfyUI, captures output
    comfy_client.py    #   HTTP client for ComfyUI API (/prompt, /object_info, /upload/image)
    workflow_install.py #  Syncs bundled workflows to ComfyUI's user directory
  stimma_video_parts.py  # Long videos in parts: plan, frame reader, join (shared by nodes/ and stp_server/)
  stimma_tools_protocol/        # EMBEDDED copy of the STP framework (see below)
  workflows/           # Bundled workflow JSON files
  tests/               # Tests (run with: python tests/test_subgraph_expansion.py)
  config.yaml.default  # Example config
```

## Key Concept: `stimma_tools_protocol` is EMBEDDED

The `stimma_tools_protocol/` directory at the repo root is a **vendored copy** of the STP framework library. It is NOT imported from `../stimma-tools-python/` at runtime. The `__init__.py` adds the plugin directory to `sys.path` so `import stimma_tools_protocol` resolves to this local copy.

When you see imports like `from stimma_tools_protocol.provider import Provider` or `from stimma_tools_protocol.protocol import JsonRpcResponse`, those resolve to files **in this repo** at `stimma_tools_protocol/`. Do not reference or modify `../stimma-tools-python/` unless explicitly asked.

## Protocol Reference

The Stimma Tools Protocol (STP) specification lives in the public
[`stimma-tools-protocol`](https://github.com/stimma-ai/stimma-tools-protocol) repository. Key points:

- JSON-RPC 2.0 over WebSocket at `/stp-v1`
- Provider registers → Stimma calls `tools.list` → `tools.execute` / `tools.cancel`
- `tools.refresh` re-scans workflows and LoRA lists
- `tools.upload` / `tools.upload_complete` for file uploads (e.g. LoRAs)
- Assets transferred out-of-band via HTTP endpoints, never embedded in JSON
- Progress via `tools.progress` notifications, results via `tools.result`

Protocol reference: https://github.com/stimma-ai/stimma-tools-protocol

## How It Works (end to end)

1. **Import time** (`__init__.py`): `setup_stp_server()` hooks WebSocket + asset routes into ComfyUI's aiohttp app
2. **Server start** (`startup.py`): `_run_provider()` creates `StimmaPluginProvider`, starts the event loop
3. **Every `tools.list`** (`provider.py`): Triggers `discover_and_register_tools()` — fetches `/object_info`, scans workflow files, builds Tool objects. Stimma sends one `tools.list` per (re)connection, so LoRAs and dynamic property enums are re-enumerated on every connection (no stale catalog after a reconnect)
4. **Discovery** (`discovery.py`): Finds JSON files containing `StimmaToolInfo` nodes, extracts all Stimma node data, returns `DiscoveredWorkflow` objects
5. **Tool building** (`tool_builder.py`): Converts each `DiscoveredWorkflow` into a `Tool` with typed parameters, LoRA enums (filtered by `path_filter`), and layout groups
6. **Execution** (`executor.py`): Injects param values + input assets into the workflow prompt, resolves Stimma node references, strips unused optional chains, queues on ComfyUI via `/prompt`, monitors progress via websocket, captures output files
7. **File watcher** (`provider.py`): Polls workflow dirs every 5s, re-discovers on changes, sends `tools.changed` notification

## Node Types

| Node | Purpose | Key Inputs |
|------|---------|------------|
| `StimmaToolInfo` | Workflow metadata | `slug`, `display_name`, `task_type`, `task_types`, `instructions` (agent guidance → STP `metadata.instructions`) |
| `StimmaPromptParam` | Text prompt | `name`, `default_text`, `required` |
| `StimmaImageParam` | Image upload | `name`, `required`, `instructions` (agent guidance for this slot → schema `description`) |
| `StimmaVideoParam` | Video upload | `name`, `required`, `instructions`, `part_frames`/`part_step`/`part_overlap`/`max_fps` (long videos, below), `fill_silence` |
| `StimmaAudioParam` | Audio upload (audio-conditioned tools) | `required`, `ui_label`, `audio_role` (`driving`/`reference`), `instructions`, `fill_silence` (faint noise in digital silence, for H3 references) |
| `StimmaMaskParam` | Mask editor | `name`, `source_image_field` |
| `StimmaKeyframesParam` | Stills, clips or sound pinned at times on the output (`x-control: keyframes`, items `{media, at, from, length, sound, picture}` with nested `x-media`; with `allow_audio` an item can be audio, or a video with `picture: false`, pinning sound alone) | `name`, `max_items`, `positions`, `fps`, `clip_min_frames`/`clip_step_frames`, `allow_sound`, `timeline_param`, `ui_order`, `allow_audio`, `instructions`. Outputs `STIMMA_KEYFRAMES` for a model adapter: `StimmaApplyKeyframesH3` loops `MiniMaxH3AddGuide`; `StimmaApplyKeyframesLTX` loops `LTXVAddGuide` (apply after each stage's own guides, then `LTXVCropGuides` fed the adapter's conditioning before upscaling/decoding). A new model needs only its own adapter |
| `StimmaResolutionParam` | Width/height | `width`, `height`, `step`, `supported_resolutions` |
| `StimmaSeedParam` | Random seed | `name` |
| `StimmaIntParam` | Integer slider | `name`, `value`, `minimum`, `maximum`, `step` |
| `StimmaFloatParam` | Float slider | `name`, `value`, `minimum`, `maximum`, `step` |
| `StimmaStringParam` | String/dropdown | `name`, `value`, `enum_values` |
| `StimmaDropdownParam` | Auto-resolved dropdown | `name` (enum from connected node's object_info) |
| `StimmaBoolParam` | Boolean toggle | `name`, `value` |
| `StimmaLoraLoader` | LoRA selection (10 slots) | `path_filter`, `lora_1`..`lora_10`, `strength_1`..`strength_10` |
| `StimmaPairedLoraLoader` | Paired LoRA (high/low noise) | `path_filter` |
| `StimmaImageOutput` | Output image | `_stimma_output_dir` (hidden) |
| `StimmaVideoOutput` | Output video | `_stimma_output_dir`, `_stimma_keep_frames` (hidden) |
| `StimmaLayoutGroup` | UI layout group | `group_label`, `param_names`, `collapsed` |

Standard STP task types include `text-to-image`, `image-to-image`, `text-to-video`,
`image-to-video`, `video-to-video`, `upscale-image`, and `upscale-video`.

## Important Patterns

### Tell the agent how to call the tool: `instructions`
An agent only sees the tool's name, description, and parameter schema. Media
inputs from several nodes merge into one `input_images` / `input_videos` /
`input_audios` list, so role and order are invisible unless written down. Use
`StimmaToolInfo.instructions` for tool-level guidance (sent as STP
`metadata.instructions`) and each media node's `instructions` for its slot (the
builder merges them as "Item 1: ... Item 2: ..." into the list's schema
`description`). Agent-facing text: no internal names or ComfyUI jargon.

### Node widgets are POSITIONAL — only ever append (workflow-breaking)

ComfyUI serializes a node's widget values as a bare positional array
(`widgets_values`) with no names. A saved workflow is therefore bound to the
exact widget ORDER the node had when it was saved. **Inserting or removing a
widget anywhere except the end of `INPUT_TYPES` silently breaks every workflow
already saved** — bundled and user-authored alike — because every widget after
the insertion point shifts by one slot.

Rules for `nodes/*.py`:

- **Append new widgets at the END of `INPUT_TYPES` (and of `execute(...)`).**
  Never insert in the middle, never reorder, never delete a widget.
- A widget you no longer want: keep the slot, ignore the value. Removing it
  shifts everything after it.
- Renaming is fine (positions don't use names); changing position is not.
- Changing a widget's TYPE is also breaking — old workflows keep supplying the
  old value type (e.g. a STRING landing in an INT slot → "Failed to convert an
  input value to a INT value" at prompt validation).

This is not theoretical. `02b4214` (2026-08-05) inserted a `required` BOOLEAN
into `StimmaImageParam`/`StimmaVideoParam` at position 2, shifting
`controlnet_types` / `ui_control` / `ui_order` for every existing workflow. Six
bundled workflows (Wan22 I2V ×2, Wan22 FLF2V ×2, SeedVR2 ×2) ended up with
`ui_control` reading `''` and `ui_order` reading the string `'videoFramePicker'`.
Symptoms were remote and delayed: an empty `x-control` means the host stops
treating the parameter as media, so input paths are never uploaded as STP
assets and a remote provider receives an unopenable local path — and once that
was worked around, prompt validation failed on the INT slot. Nothing looked
wrong at author time; it surfaced days later as two unrelated-looking bugs.

If a widget genuinely must change shape, migrate the saved workflows in the
same commit (`workflows/*.json`, editing `widgets_values` in place — preserve
order, never re-sort), and remember users have their own copies under ComfyUI's
`user/default/workflows/` that you cannot migrate.

### Long videos run in parts
A video tool takes a bounded number of frames per run (a model's frame budget,
or simply what fits in memory as frames). When a workflow's `StimmaVideoParam`
sets `part_frames`, the executor runs the same workflow once per part and joins
the results, so the caller sees one job and one video of the full length.
Nothing about parts is in the tool schema. `part_step` says which lengths the
model takes (`part_frames - k * part_step`); `max_fps` conforms faster clips
once, on one timeline for the whole clip, before cutting.

Where parts meet is chosen to hide the joins. The executor finds the clip's
hard cuts (`find_cuts`) and `next_part` ends each part on the first cut that
leaves it a fair length, so a part is a shot, or a few short ones. A join on a
cut cannot be seen, and a model renders a shot best alone: its first frames
come out soft when the shot starts part way into a part, and wrong when they
are a part's last few frames. Such a part is filled out to an accepted length
with its own last frames in reverse (`pad`); the executor sets
`_stimma_keep_frames` on the `StimmaVideoOutput` so they are never encoded.
Only a shot longer than one part is joined
inside the shot; there `part_overlap` makes neighbors share frames, which the
join fades across (a model renders each part a little differently, and a hard
cut between two renderings of one shot shows). The plan, the frame
reader and the join are in `stimma_video_parts.py` (shared by the node and the
executor); the loop is `_run_in_parts` in `executor.py`. Each part's frame count
is checked when it lands and the join is built from what came back. Only for
tools whose output lines up frame for frame with the input.

### LoRA Handling
Two node types: `StimmaLoraLoader` has 10 slots that the executor fills directly. `path_filter` uses glob patterns (`flux/**`, `wan/**;flux/**`) to filter the LoRA list from `/object_info`.

### Composite Node Expansion
`_convert_ui_to_api` in `executor.py` expands group nodes (`workflow>Name`) and subgraph nodes into their inner nodes before API conversion. PrimitiveNode/Reroute are virtual and get followed through.

### Optional Input Chain Stripping
When an optional input (e.g. `StimmaImageParam` with `required=False`) is not provided, the executor strips the entire downstream chain of required-input nodes, stopping at nodes that have the connection as optional.

### Dynamic Enums
`StimmaDropdownParam` auto-resolves its enum by tracing its output connection to the target ComfyUI node and looking up that input's COMBO spec in `/object_info`.

## Testing

```bash
python tests/test_subgraph_expansion.py   # 27 tests, needs live ComfyUI object_info
python tests/test_executor.py
```

## Development Notes

- ComfyUI's `folder_paths` module is only available at runtime inside ComfyUI — lazy-import it
- `/object_info` returns node type specs including input types, defaults, and COMBO enum lists
- The `/upload/image` endpoint uses the field name `"image"` for all file types including videos
- Muted nodes (mode=4) are skipped during prompt conversion, matching ComfyUI's frontend behavior
