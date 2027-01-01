"""StimmaPluginProvider — STP provider that serves discovered ComfyUI workflows."""

import asyncio
import logging
import os
from typing import Optional, Dict, Any, List

from stimma_tools_protocol.provider import Provider, ProviderConfig
from stimma_tools_protocol.protocol import JsonRpcError, JsonRpcErrorCode, JsonRpcResponse
from stimma_tools_protocol.tool import ToolRegistry
from stimma_tools_protocol.transport import Transport

from .config import Config
from .comfy_client import Comfy
from .lora_fingerprints import LoraFingerprints, pair_fingerprint
from .version import PRODUCT_NAME, PRODUCT_VERSION
from .manage.icon import COMFYUI_ICON_DATA_URI

MANAGEMENT_URL = "/stp-v1/manage/"

logger = logging.getLogger(__name__)


class StimmaPluginProvider(Provider):
    """STP provider for ComfyUI-Stimma.

    Manages dynamic tool discovery, LoRA enumeration, and workflow execution.
    """

    def __init__(
        self,
        config: Config,
        transport: Transport,
        comfy_client: Comfy,
    ):
        max_concurrent = max(1, len(comfy_client.instances))
        provider_config = ProviderConfig(
            provider_id=config.provider.id,
            provider_name=config.provider.name,
            server=f"{PRODUCT_NAME}/{PRODUCT_VERSION}",
            max_concurrent=max_concurrent,
            supports_cancel=True,
            media_sidecars=True,
            preview_frames=True,
            presentation={
                "icon": COMFYUI_ICON_DATA_URI,
                "management_url": MANAGEMENT_URL,
            },
            provider_state=True,
        )
        self._tool_registry = ToolRegistry()
        super().__init__(provider_config, transport, tool_registry=self._tool_registry)

        self._plugin_config = config
        self._comfy_client = comfy_client
        # Keep the host's queue view honest as jobs get (or wait for) an instance.
        comfy_client.on_lease_change = lambda: asyncio.ensure_future(self.push_queue_status())
        self._object_info: Optional[Dict[str, Any]] = None
        # Fingerprint of models/custom_nodes at the time _object_info was last
        # fetched. /object_info is tens of MB and ComfyUI rebuilds it by
        # scanning the model dirs on every request, so we only refetch when this
        # fingerprint actually changes (a model/LoRA/custom-node added/removed).
        self._object_info_fingerprint: Optional[str] = None
        # (deps_fingerprint, workflow_snapshot) captured at the last successful
        # tool build — lets a tools.list short-circuit when nothing changed.
        self._last_build_wf_snapshot: Optional[Dict[str, float]] = None
        self._discovery_lock = asyncio.Lock()
        self._discovered_workflows: Dict[str, Any] = {}  # slug → DiscoveredWorkflow
        self._previous_slugs: set = set()
        self._watcher_task: Optional[asyncio.Task] = None
        self._workflow_snapshot: Dict[str, float] = {}  # filepath → mtime
        self._deps_snapshot: Optional[str] = None  # hash of models + custom_nodes dirs
        self._initial_discovery_done = False
        self._pending_uploads: Dict[str, dict] = {}  # upload_id → {asset_id, filename, subdir}
        # Whether the registry currently includes needs_setup tools (only when
        # the connected host advertised `tool_status`).
        self._registered_with_status = False
        # Management surface (downloads, instances, restarts, ...) — attached
        # by startup once the aiohttp app is available.
        self.manager = None
        # Provider-level state last sent to the host.
        self._last_state: Optional[tuple] = None
        self._lora_fingerprints = LoraFingerprints()

    def _build_capabilities(self) -> dict:
        return {**super()._build_capabilities(), "file_fingerprints": True}

    @property
    def plugin_config(self) -> Config:
        return self._plugin_config

    @property
    def comfy_client(self) -> Comfy:
        return self._comfy_client

    @property
    def object_info(self) -> Optional[Dict[str, Any]]:
        return self._object_info

    def _ensure_watcher_started(self):
        """Start the filesystem watcher once."""
        if self._watcher_task is None or self._watcher_task.done():
            self._watcher_task = asyncio.create_task(self._watch_workflows())

    async def start(self, asset_manager=None) -> None:
        """Start provider and begin background filesystem watching immediately."""
        await super().start(asset_manager=asset_manager)
        self._ensure_watcher_started()
        self._lora_fingerprints.kick()

    async def stop(self) -> None:
        """Stop provider and cancel background filesystem watching."""
        if self._watcher_task and not self._watcher_task.done():
            self._watcher_task.cancel()
            try:
                await self._watcher_task
            except asyncio.CancelledError:
                pass
        await super().stop()

    async def discover_and_register_tools(self, force: bool = False):
        """Scan for workflows, build tools, and register them.

        Hot-path cost control: ComfyUI's /object_info is tens of MB and is
        rebuilt server-side (by scanning every model directory) on each request,
        so fetching it on every tools.list is the single largest source of
        latency. We avoid it in two ways:

        * Refetch /object_info only when the on-disk model/custom-node
          fingerprint changes (a model, LoRA, or custom node added/removed).
        * Skip the whole rebuild when neither the workflow files nor that
          fingerprint changed since the last successful build — a steady-state
          tools.list then costs only two cheap local directory walks.

        Freshness is preserved: a new LoRA/model changes the fingerprint, which
        forces a refetch (and the file watcher independently catches changes
        within its poll interval). Pass force=True to rebuild unconditionally.
        """
        # Off the event loop: it is ComfyUI's own, and these directories can be
        # on slow or stalled network storage.
        deps_fingerprint = await asyncio.to_thread(self._snapshot_comfyui_deps)
        wf_snapshot = await asyncio.to_thread(self._snapshot_workflow_files)

        async with self._discovery_lock:
            nothing_changed = (
                not force
                and self._initial_discovery_done
                and self._object_info is not None
                and deps_fingerprint == self._object_info_fingerprint
                and wf_snapshot == self._last_build_wf_snapshot
            )
            if nothing_changed:
                return False  # Registry already current — keep it as-is.

            return await self._rebuild_tools(deps_fingerprint, wf_snapshot, force=force)

    async def _rebuild_tools(self, deps_fingerprint, wf_snapshot, force: bool = False):
        """Refetch object_info if stale, then re-scan and rebuild the registry."""
        from .discovery import discover_workflows
        from .tool_builder import build_tools_from_workflows

        # Refresh object_info for dynamic enums (samplers, schedulers, LoRAs)
        # only when models/custom_nodes changed (or we've never fetched it, or
        # an explicit refresh was requested).
        if force or self._object_info is None or deps_fingerprint != self._object_info_fingerprint:
            try:
                self._object_info = await self._comfy_client.get_object_info()
                self._object_info_fingerprint = deps_fingerprint
            except Exception as e:
                logger.error(
                    f"\033[31m\u2718 Failed to fetch ComfyUI object_info: {e}\033[0m"
                )
                if self._object_info is None:
                    self._object_info = {}

        # Discover workflows
        workflows = discover_workflows(self._plugin_config, object_info=self._object_info)
        self._discovered_workflows = {w.tool_info["slug"]: w for w in workflows if w.tool_info.get("slug")}

        # Register workflows that validated cleanly. When the host advertised
        # `tool_status` it also gets the ones with missing nodes/models,
        # flagged needs_setup (it must not run or pick them); otherwise those
        # stay invisible on the wire and only the manager UI shows them.
        include_needs_setup = self.host_wants_tool_status
        registerable = [w for w in workflows if include_needs_setup or not w.warnings]
        self._registered_with_status = include_needs_setup

        # Build Tool objects
        tools = build_tools_from_workflows(
            registerable,
            self._object_info,
            self._plugin_config,
            self,
        )

        # Register
        self._tool_registry.clear()
        for tool in tools:
            self._tool_registry.register(tool)

        self._last_build_wf_snapshot = wf_snapshot
        self._lora_fingerprints.kick()

        # Check if tool list changed (identity or readiness)
        current_slugs = {(t.slug, t.status) for t in tools}
        changed = current_slugs != self._previous_slugs
        self._previous_slugs = current_slugs
        if self.manager is not None:
            try:
                self.manager.on_tools_rebuilt(workflows, tools, changed)
            except Exception:
                logger.debug("manager.on_tools_rebuilt failed", exc_info=True)
        return changed

    async def _handle_tools_list(self, request):
        """Re-enumerate tools, LoRAs, and property values on every tools.list.

        Stimma sends exactly one tools.list immediately after each
        (re)connection handshake, so re-running discovery here guarantees a
        freshly-connected client always sees the *current* LoRA list and
        dynamic property enums (samplers, schedulers, dropdowns) — never a
        stale catalog cached from an earlier session. This is what makes a
        LoRA copied onto the box after ComfyUI started show up on reconnect
        without needing a ComfyUI restart.

        discover_and_register_tools() refetches /object_info but preserves the
        previous value if the ComfyUI fetch fails, and only clears+re-registers
        the tool registry once a build succeeds — so a transient hiccup rebuilds
        the same catalog rather than wiping it, and the next connection
        self-heals.
        """
        first = not self._initial_discovery_done
        try:
            await self.discover_and_register_tools()
        except Exception:
            logger.error(
                "\033[1m\033[35m[STP]\033[0m "
                "\033[31mDiscovery failed during tools.list — "
                "returning last known tools\033[0m",
                exc_info=True,
            )

        if first:
            self._initial_discovery_done = True
            n = len(self._tool_registry.list())
            logger.info(
                f"\033[1m\033[35m[STP]\033[0m Provider ready — "
                f"\033[1m{n}\033[0m tool(s) registered"
            )
        return await super()._handle_tools_list(request)

    async def on_registered(self):
        """After (re)registration: align registry with host capabilities, send state."""
        if self._initial_discovery_done and self._registered_with_status != self.host_wants_tool_status:
            try:
                await self.discover_and_register_tools(force=True)
            except Exception:
                logger.debug("rebuild after registration failed", exc_info=True)
        self._last_state = None  # force a resend for the new session
        await self.push_state()
        await self.push_queue_status()

    async def _send_queue_status(self) -> None:
        """queue.status with live capacity: only healthy instances take jobs.

        Registration advertises every configured instance (the host reads
        max_concurrent once per connection). Jobs beyond the healthy count wait
        here for a healthy instance, so they are reported as queued, not
        running, and capacity drops while an instance is down.
        """
        if not self._handler:
            return
        comfy = self._comfy_client
        started = len(self._running_jobs)
        running = min(started, comfy.in_use)
        await self._handler.send_notification("queue.status", {
            "queued": len(self._queued_jobs) + started - running,
            "running": running,
            "capacity": comfy.capacity,
        })

    async def push_queue_status(self) -> None:
        try:
            await self._send_queue_status()
        except Exception:
            logger.debug("queue.status send failed", exc_info=True)

    async def push_state(self, force: bool = False):
        """Compute and send provider.state if it changed (or force)."""
        state, summary = ("ready", None)
        attention = None
        if self.manager is not None:
            try:
                state, summary = self.manager.provider_state()
                attention = self.manager.provider_attention()
            except Exception:
                logger.debug("manager.provider_state failed", exc_info=True)
        cur = (state, summary, attention)
        if force or cur != self._last_state:
            self._last_state = cur
            try:
                await self.send_state(state, summary, attention=attention)
            except Exception:
                logger.debug("send_state failed", exc_info=True)

    async def on_refresh(self):
        """Handle tools.refresh — rescan workflows and update tools."""
        # Explicit refresh: rebuild unconditionally (and refetch object_info)
        # rather than trusting the change-detection short-circuit.
        changed = await self.discover_and_register_tools(force=True)
        if changed:
            logger.info("Tool list changed during refresh, notifying Stimma")
            await self.notify_tools_changed()

    def get_workflow(self, slug: str):
        """Get a discovered workflow by tool slug."""
        return self._discovered_workflows.get(slug)

    def _snapshot_workflow_files(self) -> Dict[str, float]:
        """Get mtime snapshot of all workflow files that should trigger refresh.

        Includes ComfyUI workflow directories (discovery targets) and the plugin's
        bundled workflows source directory so source edits can re-run sync.
        """
        from .discovery import _get_comfyui_workflow_dirs, _is_scannable_json

        snapshot = {}
        dirs = list(_get_comfyui_workflow_dirs())
        dirs.extend(self._plugin_config.discovery.extra_workflow_dirs)

        plugin_wf = os.path.join(os.path.dirname(os.path.dirname(__file__)), "workflows")
        if os.path.isdir(plugin_wf):
            dirs.append(plugin_wf)

        for directory in dirs:
            if not os.path.isdir(directory):
                continue
            for root, _dirs, files in os.walk(directory):
                for f in files:
                    if not _is_scannable_json(f):
                        continue
                    path = os.path.join(root, f)
                    try:
                        snapshot[path] = os.path.getmtime(path)
                    except OSError:
                        pass
        return snapshot

    def _snapshot_comfyui_deps(self) -> str:
        """Lightweight fingerprint of models/ and custom_nodes/ directories.

        Returns a string hash that changes when models or custom nodes are
        added or removed.  Model subfolders are walked recursively (by name,
        not mtime) so nested additions like loras/flux/foo.safetensors are
        caught; custom_nodes uses a top-level listing.  os.walk reads dir
        entries via os.scandir without stat-ing files, so it stays cheap
        enough to call every poll cycle.
        """
        import hashlib
        parts = []

        try:
            import folder_paths
            base = folder_paths.base_path
        except (ImportError, AttributeError):
            return ""

        # custom_nodes: top-level directory listing
        cn_dir = os.path.join(base, "custom_nodes")
        if os.path.isdir(cn_dir):
            try:
                entries = sorted(os.listdir(cn_dir))
                parts.append(f"cn:{','.join(entries)}")
            except OSError:
                pass

        # Models: ComfyUI's registry already includes paths loaded from
        # extra_model_paths.yaml, including categories added by custom nodes.
        # Include those dynamic categories as well as the core names so adding a
        # model anywhere ComfyUI knows about invalidates our object_info cache.
        core_model_subdirs = [
            "checkpoints", "unet", "diffusion_models", "loras",
            "vae", "clip", "text_encoders", "clip_vision", "controlnet",
            "embeddings", "latent_upscale_models", "upscale_models",
            "ipadapter",
        ]
        registered = getattr(folder_paths, "folder_names_and_paths", {})
        model_subdirs = list(dict.fromkeys(core_model_subdirs + list(registered)))
        for subdir in model_subdirs:
            try:
                dirs = folder_paths.get_folder_paths(subdir)
            except Exception:
                continue
            for d in dirs:
                if not os.path.isdir(d):
                    continue
                try:
                    # Recursive listing so models added in nested folders
                    # (e.g. loras/flux/foo.safetensors) are detected. A
                    # top-level os.listdir() misses them because the parent
                    # subfolder already exists — and LoRAs are almost always
                    # organized in subdirs (matching path_filter like "flux/**").
                    # os.walk uses os.scandir and we never read/stat files, so
                    # this stays cheap even on large model libraries.
                    # followlinks=True to match ComfyUI's own folder scan —
                    # training-output dirs symlinked into loras/ must count
                    # toward the fingerprint or new checkpoints never trigger
                    # tools.changed. The visited set breaks symlink cycles.
                    names = []
                    visited = set()
                    for root, subdirs_, files in os.walk(d, followlinks=True):
                        real = os.path.realpath(root)
                        if real in visited:
                            subdirs_[:] = []
                            continue
                        visited.add(real)
                        rel_root = os.path.relpath(root, d)
                        for f in files:
                            names.append(
                                f if rel_root == "." else os.path.join(rel_root, f)
                            )
                    parts.append(f"{subdir}:{','.join(sorted(names))}")
                except OSError:
                    pass

        # Pipeline files and the isolated runtime aren't ComfyUI COMBO models.
        # Their completion/removal must also refresh workflow readiness.
        from audio_runtime import missing_moss_files, runtime_ready
        parts.append(f"moss:{runtime_ready()}:{','.join(missing_moss_files(folder_paths.models_dir))}")
        h = hashlib.md5("|".join(parts).encode()).hexdigest()
        return h

    async def _watch_workflows(self):
        """Poll workflow directories and ComfyUI deps for changes, re-discover when needed."""
        self._workflow_snapshot = await asyncio.to_thread(self._snapshot_workflow_files)
        self._deps_snapshot = await asyncio.to_thread(self._snapshot_comfyui_deps)
        interval = self._plugin_config.discovery.watch_interval
        if interval <= 0:
            logger.info("Workflow file watching disabled (watch_interval <= 0)")
            return

        logger.info(
            f"\033[1m\033[35m[STP]\033[0m File watcher active (every {interval}s)"
        )

        while True:
            await asyncio.sleep(interval)
            try:
                new_snapshot = await asyncio.to_thread(self._snapshot_workflow_files)
                new_deps = await asyncio.to_thread(self._snapshot_comfyui_deps)
                workflows_changed = new_snapshot != self._workflow_snapshot
                deps_changed = new_deps != self._deps_snapshot

                if workflows_changed or deps_changed:
                    if workflows_changed:
                        plugin_wf = os.path.join(os.path.dirname(os.path.dirname(__file__)), "workflows")
                        changed_paths = set(new_snapshot.keys()) ^ set(self._workflow_snapshot.keys())
                        for path, mtime in new_snapshot.items():
                            if self._workflow_snapshot.get(path) != mtime:
                                changed_paths.add(path)
                        self._workflow_snapshot = new_snapshot
                        logger.info(
                            "\033[1m\033[35m[STP]\033[0m "
                            "Workflow files changed, re-scanning..."
                        )
                        if any(path.startswith(plugin_wf + os.sep) for path in changed_paths):
                            from .workflow_install import sync_bundled_workflows
                            sync_bundled_workflows()
                    if deps_changed:
                        self._deps_snapshot = new_deps
                        logger.info(
                            "\033[1m\033[35m[STP]\033[0m "
                            "Models or custom nodes changed, re-scanning..."
                        )
                    await self.discover_and_register_tools()
                    await self.notify_tools_changed()
                    logger.info(
                        f"\033[1m\033[35m[STP]\033[0m "
                        f"Notified Stimma — "
                        f"\033[1m{len(self._tool_registry.list())}\033[0m tool(s)"
                    )
            except asyncio.CancelledError:
                return
            except Exception as e:
                logger.error(
                    f"\033[1m\033[35m[STP]\033[0m \033[31mWatcher error: {e}\033[0m",
                    exc_info=True,
                )

    async def _handle_request(self, request):
        """Override to intercept upload methods before base class routing."""
        if request.method == "tools.upload":
            return await self._handle_tools_upload(request)
        elif request.method == "tools.upload_complete":
            return await self._handle_tools_upload_complete(request)
        elif request.method == "tools.file_fingerprints":
            return self._handle_file_fingerprints(request)
        return await super()._handle_request(request)

    def _handle_file_fingerprints(self, request):
        """Answer from memory; hashing happens on the background worker."""
        params = request.params or {}
        tool = self._tool_registry.get(params.get("tool_id"))
        parameter = next((p for p in tool.parameters if p.name == params.get("parameter")), None) if tool else None
        if parameter is None:
            error = JsonRpcError.from_code(JsonRpcErrorCode.INVALID_PARAMS, "Unknown tool or parameter")
            return JsonRpcResponse.failure(request.id, error)

        items = parameter.items or {}
        values = ((items.get("properties") or {}).get("path") or {}).get("enum") or []
        pairs = {p["display"]: p for p in items.get("x-pairs") or []}
        names = []
        for value in values:
            pair = pairs.get(value)
            names.extend((pair["high"], pair["low"]) if pair else (value,))
        found, pending = self._lora_fingerprints.lookup(names)

        fingerprints = {}
        for value in values:
            pair = pairs.get(value)
            fingerprints[value] = (
                pair_fingerprint(found.get(pair["high"]), found.get(pair["low"])) if pair else found.get(value)
            )
        return JsonRpcResponse.success(request.id, {"fingerprints": fingerprints, "pending": pending})

    async def _handle_tools_upload(self, request):
        """Handle tools.upload — accept an incoming LoRA file upload."""
        params = request.params or {}
        upload_id = params.get("upload_id", "")
        tool_id = params.get("tool_id", "")
        filename = params.get("filename", "")

        # Look up the workflow to find path_filter
        workflow = self._discovered_workflows.get(tool_id)
        if not workflow:
            return JsonRpcResponse.success(request.id, {
                "accepted": False,
                "error": f"Unknown tool: {tool_id}",
            })

        # Find the lora node's path_filter
        path_filter = ""
        for node in workflow.lora_nodes:
            path_filter = node.get("inputs", {}).get("path_filter", "")
            break

        subdir = self._get_upload_subdir(path_filter)

        # Preserve extension from the original filename
        _, ext = os.path.splitext(filename)
        asset_id = f"{upload_id}{ext}"

        self._pending_uploads[upload_id] = {
            "asset_id": asset_id,
            "filename": filename,
            "subdir": subdir,
        }

        logger.info(
            f"\033[1m\033[35m[STP]\033[0m Upload accepted: {filename} → {subdir}/"
        )

        return JsonRpcResponse.success(request.id, {
            "accepted": True,
            "asset_id": asset_id,
        })

    async def _handle_tools_upload_complete(self, request):
        """Handle tools.upload_complete — install the uploaded LoRA file."""
        params = request.params or {}
        upload_id = params.get("upload_id", "")

        upload = self._pending_uploads.pop(upload_id, None)
        if not upload:
            return JsonRpcResponse.success(request.id, {
                "success": False,
                "error": f"Unknown upload_id: {upload_id}",
            })

        asset_id = upload["asset_id"]
        filename = upload["filename"]
        subdir = upload["subdir"]

        try:
            # Read file bytes from asset storage
            data = await self.assets.download(asset_id)

            # Get LoRA base directory from ComfyUI
            import folder_paths
            lora_dirs = folder_paths.get_folder_paths("loras")
            base_dir = lora_dirs[0]

            # Write to target location
            if subdir:
                dest_dir = os.path.join(base_dir, subdir)
            else:
                dest_dir = base_dir
            os.makedirs(dest_dir, exist_ok=True)

            dest_path = os.path.join(dest_dir, filename)
            with open(dest_path, "wb") as f:
                f.write(data)

            # Clean up the asset copy
            try:
                await self.assets.delete(asset_id)
            except Exception:
                pass

            installed_path = f"{subdir}/{filename}" if subdir else filename

            logger.info(
                f"\033[1m\033[35m[STP]\033[0m LoRA installed: {installed_path}"
            )

            return JsonRpcResponse.success(request.id, {
                "success": True,
                "installed_path": installed_path,
            })

        except Exception as e:
            logger.error(
                f"\033[1m\033[35m[STP]\033[0m \033[31mUpload install failed: {e}\033[0m",
                exc_info=True,
            )
            return JsonRpcResponse.success(request.id, {
                "success": False,
                "error": str(e),
            })

    @staticmethod
    def _get_upload_subdir(path_filter: str) -> str:
        """Extract directory prefix from a path_filter pattern.

        Examples:
            "flux/**" → "flux"
            "wan/**;flux/**" → "wan"
            "**" or "" → ""
        """
        if not path_filter or not path_filter.strip():
            return ""
        first_pattern = path_filter.split(";")[0].strip()
        prefix = first_pattern.split("*")[0].rstrip("/")
        return prefix
