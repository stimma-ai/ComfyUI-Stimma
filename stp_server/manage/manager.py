"""Manager — the brain behind /stp-v1/manage.

Owns instance monitoring, the operations registry (Activity), downloads,
node installs, restart/update, and the workflow readiness view. Feeds
provider-level state + milestone notifications back over STP.
"""

import asyncio
import logging
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import aiohttp

from . import credentials, jobs, nodes as nodepacks, resolve, runtimes, update as updater
from .downloads import DownloadManager, probe_hf
from .instances import InstanceMonitor, disk_stats, is_local_addr, merge_comfy_gpu_memory
from .ops import (
    OperationRegistry, Operation, STATE_QUEUED, STATE_RUNNING, STATE_DONE,
    STATE_FAILED, STATE_PAUSED,
)

logger = logging.getLogger(__name__)

_PLUGIN_DIR = Path(__file__).resolve().parent.parent.parent
_STATE_DIR = _PLUGIN_DIR / ".stimma-manage"


def _fmt_gb(n: Optional[float]) -> str:
    if not n:
        return "?"
    gb = n / (1024 ** 3)
    return f"{gb:.0f} GB" if gb >= 10 else f"{gb:.1f} GB"


def _required_issues(workflow) -> list:
    return [issue for issue in (workflow.issues or []) if not issue.get("optional")]


def _running_jobs_view(statuses, live_jobs: dict) -> tuple:
    """Overlay websocket-driven Stimma job state on the slower queue sample."""
    running, pending = [], 0
    seen_prompt_ids = set()
    for status in statuses:
        for sampled in status.running:
            prompt_id = sampled.get("prompt_id")
            live = live_jobs.get(prompt_id)
            if sampled.get("ours") and live is None:
                continue
            merged = {**sampled, "addr": status.addr}
            if live:
                merged.update({k: live.get(k) for k in
                               ("title", "request_id", "started_at", "progress")})
            running.append(merged)
            seen_prompt_ids.add(prompt_id)
        pending += status.pending
    for prompt_id, live in live_jobs.items():
        if prompt_id in seen_prompt_ids or not live.get("progress"):
            continue
        running.append({"prompt_id": prompt_id, "ours": True, **live})
    return running, pending


def _jobs(n: int) -> str:
    return f"{n} job" if n == 1 else f"{n} jobs"


def instances_down_summary(s: dict) -> str:
    """Plain-words banner for a partly down pool, e.g. from summary()."""
    down, total, healthy = s["down"], s["total"], s["healthy"]
    if len(down) == 1:
        what = f"ComfyUI instance {down[0]} is down"
    else:
        what = f"{len(down)} of {total} ComfyUI instances are down"
    return f"{what}, so Stimma is running {_jobs(healthy)} at a time instead of {total}"


class Manager:
    def __init__(self, provider, config):
        self.provider = provider
        self.config = config
        self.ops = OperationRegistry(_STATE_DIR / "operations.json")
        self.downloads = DownloadManager(self.ops, on_complete=self._on_download_complete)
        self.instances = InstanceMonitor(provider.comfy_client, our_prompt_ids_fn=jobs.snapshot)
        self._workflows: List[Any] = []       # DiscoveredWorkflow list from last rebuild
        self._tools_by_slug: Dict[str, Any] = {}
        self._restart_needed: List[str] = []   # reasons
        self._dismissed_failures: set = set()
        self._op_states = {op.id: op.state for op in self.ops.all()}
        self._started = False
        self._setup_tasks = set()
        self._session: Optional[aiohttp.ClientSession] = None
        self.ops.on_change(self._on_op_change)
        self.instances.on_change(self._on_instances_change)
        # Instances confirmed down, so recovery can be announced.
        self._down_addrs: set = set()
        provider.comfy_client.on_unreachable = self.instances.poll_soon

    # ------------------------------------------------------------------ lifecycle
    def start(self):
        if self._started:
            return
        self._started = True
        self.instances.start()
        self.downloads.resume_all_queued()
        asyncio.create_task(self._background_update_check())

    async def stop(self):
        tasks = list(self._setup_tasks)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await self.instances.stop()
        await self.downloads.stop()
        if self._session and not self._session.closed:
            await self._session.close()

    async def _background_update_check(self):
        while True:
            try:
                await updater.status()
                await self.provider.push_state()
            except Exception:
                pass
            # status() keeps remote checks cached for six hours, while this
            # lightweight pass notices a locally updated checkout promptly.
            await asyncio.sleep(30)

    def log(self, line: str):
        logger.info("[manage] %s", line)

    def _start_setup_task(self, coroutine):
        if not hasattr(self, "_setup_tasks"):
            self._setup_tasks = set()
        task = asyncio.create_task(coroutine)
        self._setup_tasks.add(task)
        task.add_done_callback(self._setup_tasks.discard)

    # ------------------------------------------------------------------ hooks
    def on_tools_rebuilt(self, workflows, tools, changed: bool):
        self._workflows = list(workflows)
        self._tools_by_slug = {t.slug: t for t in tools}
        # Any setup group whose ops are all done and whose workflow is now ready → notify.
        for w in self._workflows:
            slug = w.tool_info.get("slug")
            if not slug or w.warnings:
                continue
            group = f"setup:{slug}"
            group_ops = [o for o in self.ops.all() if o.group == group]
            if not group_ops:
                continue
            pending = [o for o in group_ops if not o.meta.get("notified")]
            if pending and all(o.state == STATE_DONE for o in group_ops):
                for o in group_ops:
                    o.meta["notified"] = True
                self.ops.save()
                asyncio.ensure_future(self.provider.notify(
                    id=f"workflow-ready:{slug}", level="info",
                    title=f"{w.tool_info.get('display_name') or slug} is ready",
                    action="manage", anchor="workflows",
                ))
        asyncio.ensure_future(self.provider.push_state())

    async def _on_instances_change(self):
        s = self.instances.summary()
        self.log(f"instances: {s['healthy']}/{s['total']} healthy" + (f", down: {', '.join(s['down'])}" if s['down'] else ""))
        down = set(s["down"])
        went_down = sorted(down - self._down_addrs)
        came_back = sorted(a for a in self._down_addrs - down if a not in s["checking"])
        self._down_addrs = down
        await self.provider.push_state()
        await self.provider.push_queue_status()
        total, healthy = s["total"], s["healthy"]
        for addr in went_down:
            await self.provider.notify(
                id=f"instance-down:{addr}", level="warning",
                title=f"ComfyUI instance {addr} is down",
                body=(f"Stimma is running {_jobs(healthy)} at a time instead of {total} until it's back."
                      if healthy else "Stimma can't run jobs until an instance is back."),
                action="manage", anchor="overview",
            )
        for addr in came_back:
            await self.provider.notify(
                id=f"instance-up:{addr}", level="info",
                title=f"ComfyUI instance {addr} is back",
                body=f"Stimma is running {_jobs(healthy)} at a time{' again' if healthy == total else ''}.",
                action="manage", anchor="overview",
            )

    def _on_op_change(self, op: Operation):
        previous_state = self._op_states.get(op.id)
        self._op_states[op.id] = op.state
        if op.state == STATE_FAILED and op.kind in ("download", "peer_download", "install_runtime"):
            asyncio.ensure_future(self.provider.notify(
                id=f"download-failed:{op.id}", level="error",
                title=f"Setup failed: {op.title}", body=op.error, action="manage", anchor="activity",
            ))
        # Progress updates can fire many times per second. Provider state only
        # changes when the operation itself changes lifecycle state.
        if previous_state != op.state:
            asyncio.ensure_future(self.provider.push_state())

    async def _on_download_complete(self, op: Operation, ok: bool):
        if ok:
            self.log(f"downloaded {op.meta.get('filename')}")
            # Poke discovery so the tool flips to ready quickly (the file
            # watcher's fingerprint would catch it within its interval anyway).
            await self._refresh_setup()

    async def _refresh_setup(self):
        try:
            await self.provider.discover_and_register_tools(force=True)
            await self.provider.notify_tools_changed()
        except Exception:
            logger.debug("post-setup rescan failed", exc_info=True)

    # ------------------------------------------------------------------ provider state
    def provider_state(self):
        s = self.instances.summary()
        if s["down"] and s["healthy"] == 0 and not s["checking"]:
            return "error", "No ComfyUI instance is reachable"
        if s["down"]:
            return "warning", instances_down_summary(s)
        if self._restart_needed:
            if "comfyui-manager" in self._restart_needed:
                return "warning", "Restart ComfyUI to enable automatic custom-node setup"
            return "warning", "Restart ComfyUI to finish setup"
        if self.plugin_restart_required():
            return "warning", "ComfyUI-Stimma updated. Restart ComfyUI to apply."
        # Historical or paused manager operations belong in Activity. They may
        # need attention, but they do not impair a healthy ComfyUI provider.
        # Keep provider health reserved for actual capability/reachability state.
        active = [o for o in self.ops.all() if o.state in (STATE_QUEUED, STATE_RUNNING)]
        if active:
            if len(active) == 1:
                return "in_progress", active[0].title
            return "in_progress", f"{len(active)} operations in progress"
        return "ready", None

    def provider_attention(self):
        update_status = updater.cached_status()
        if update_status and update_status.get("update_available"):
            return "update_available"
        return None

    def plugin_restart_required(self):
        update_status = updater.cached_status()
        return bool(update_status and update_status.get("restart_required"))

    def restart_reasons(self):
        reasons = list(self._restart_needed)
        if self.plugin_restart_required() and "update" not in reasons:
            reasons.append("update")
        return reasons

    # ------------------------------------------------------------------ overview
    async def overview(self) -> dict:
        self.instances.touch()
        st = self.instances.statuses
        # Group instances by host; local host gets nvidia-smi GPUs.
        hosts: Dict[str, dict] = {}
        for s in st:
            key = "local" if s.local else s.addr.rsplit(":", 1)[0]
            h = hosts.setdefault(key, {"host": key, "local": s.local, "instances": [], "gpus": [], "reachable": False, "checking": False})
            instance = s.to_dict()
            instance["checking"] = self.instances.is_checking(s)
            h["instances"].append(instance)
            if instance["checking"]:
                h["checking"] = True
            if s.healthy:
                h["reachable"] = True
        if "local" in hosts:
            local = hosts["local"]
            devices = [
                device
                for instance in local["instances"]
                for device in (instance.get("devices") or [])
            ]
            local["gpus"] = merge_comfy_gpu_memory(self.instances.gpus(), devices)
        # Remote hosts: derive GPU cards from /system_stats devices (no util) or peer manage API
        for key, h in hosts.items():
            if key == "local":
                continue
            peer = await self._peer_host_stats(h["instances"])
            if peer:
                h["gpus"] = peer.get("gpus", [])
            if not h["gpus"]:
                for inst in h["instances"]:
                    for d in inst.get("devices") or []:
                        if d.get("type") == "cuda" or "cuda" in str(d.get("name", "")).lower():
                            h["gpus"].append({"index": d.get("index"), "name": d.get("name"), "util": None,
                                              "mem_used": (d.get("vram_total") or 0) - (d.get("vram_free") or 0),
                                              "mem_total": d.get("vram_total"), "temp": None})
        live_jobs = jobs.snapshot()
        running, pending = _running_jobs_view(st, live_jobs)
        # Provider-side queue (jobs accepted but not yet on a Comfy instance)
        try:
            qs = {"queued": len(self.provider._queued_jobs), "running": len(self.provider._running_jobs)}
        except Exception:
            qs = {"queued": 0, "running": 0}
        upd = await updater.status()
        # A manager view can be the first thing to trigger the cached update
        # check. Reflect its persistent attention state in the host immediately.
        await self.provider.push_state()
        state, summary = self.provider_state()
        instance_summary = self.instances.summary()
        active_ops = [o for o in self.ops.all() if o.state in (STATE_QUEUED, STATE_RUNNING)]
        attention_ops = [o for o in self.ops.all()
                         if o.state == STATE_PAUSED or
                         (o.state == STATE_FAILED and o.id not in self._dismissed_failures)]
        return {
            "state": state, "summary": summary,
            "checking": bool(instance_summary["checking"]),
            "activity_active_count": len(active_ops),
            "activity_attention_count": len(attention_ops),
            "comfyui_manager": self.comfyui_manager_status(),
            "hosts": list(hosts.values()),
            "running": running, "pending": pending, "stp_queue": qs,
            "disk": disk_stats(resolve.model_dirs()),
            "plugin": upd,
            "restart_needed": self.restart_reasons(),
            "tools_ready": sum(1 for w in self._workflows if not w.warnings and w.tool_info.get("slug")),
            "instances_total": len(st), "instances_healthy": sum(1 for s in st if s.healthy),
        }

    async def _get_session(self):
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=6))
        return self._session

    async def _peer_host_stats(self, insts: list) -> Optional[dict]:
        for inst in insts:
            if not inst.get("healthy"):
                continue
            try:
                s = await self._get_session()
                async with s.get(f"http://{inst['addr']}/stp-v1/manage/api/host") as r:
                    if r.status == 200:
                        return await r.json()
            except Exception:
                continue
        return None

    def host_stats(self) -> dict:
        return {"gpus": self.instances.gpus(), "disk": disk_stats(resolve.model_dirs()),
                "model_dirs": resolve.model_dirs(), "hostname": os.uname().nodename if hasattr(os, "uname") else ""}

    # ------------------------------------------------------------------ jobs
    async def cancel_job(self, prompt_id: str, addr: Optional[str]) -> bool:
        rid = jobs.request_id_for(prompt_id)
        if rid:
            job = self.provider._running_jobs.get(rid)
            if job:
                job.cancelled = True
                if job.task and not job.task.done():
                    job.task.cancel()
                return True
        # Not ours (or unknown): interrupt / dequeue on the instance directly
        for inst in self.provider.comfy_client.instances:
            if addr and inst.addr != addr:
                continue
            try:
                s = await self._get_session()
                async with s.post(f"http://{inst.addr}/queue", json={"delete": [prompt_id]}) as r:
                    pass
                async with s.post(f"http://{inst.addr}/interrupt") as r:
                    pass
                return True
            except Exception:
                continue
        return False

    # ------------------------------------------------------------------ workflows
    def _scan(self):
        from .. import discovery
        return discovery.LAST_SCAN

    def workflows_view(self) -> dict:
        scan = self._scan()
        items = []
        active_groups = {o.group for o in self.ops.active() if o.group}
        for w in self._workflows:
            slug = w.tool_info.get("slug") or ""
            if not slug:
                continue
            state = "ready" if not w.warnings else "needs_setup"
            summary = self._setup_summary(w)
            items.append({
                "slug": slug,
                "name": w.tool_info.get("display_name") or slug,
                "task_types": w.tool_info.get("task_types") or [],
                "file": os.path.basename(w.file_path),
                "path": w.file_path,
                "bundled": os.sep + "Stimma" + os.sep in w.file_path,
                "state": state,
                "issues": _required_issues(w) or [{"kind": "other", "name": x} for x in w.warnings],
                "summary": summary,
                "in_progress": f"setup:{slug}" in active_groups,
            })
        others = []
        if scan:
            for o in scan.others:
                others.append({
                    "file": os.path.basename(o.file_path), "path": o.file_path,
                    "state": "error" if o.error else ("incomplete" if o.has_stimma_nodes else "other"),
                    "detail": o.error or ("Has Stimma nodes but no StimmaToolInfo" if o.has_stimma_nodes else "Not a Stimma workflow"),
                })
            for slug, kept, skipped in scan.duplicates:
                others.append({"file": os.path.basename(skipped), "path": skipped, "state": "duplicate",
                               "detail": f"Duplicate slug '{slug}' — {os.path.basename(kept)} is used"})
        return {"tools": sorted(items, key=lambda i: (i["state"] != "ready", i["name"].lower())),
                "others": sorted(others, key=lambda i: i["file"].lower()),
                "directories": scan.directories if scan else []}

    def _setup_summary(self, w) -> Optional[str]:
        if not w.warnings:
            return None
        parts = []
        total = 0
        unresolved = 0
        gated = False
        node_count = 0
        required_issues = _required_issues(w)
        for i in required_issues:
            if i["kind"] == "missing_node":
                node_count += 1
            elif i["kind"] == "missing_model":
                src = resolve.resolve_source(i["name"], w.model_hints)
                if not src:
                    unresolved += 1
                else:
                    total += src.get("size") or 0
                    gated = gated or bool(src.get("gated"))
            elif i["kind"] == "missing_checkpoint":
                unresolved += 1
            elif i["kind"] == "missing_runtime":
                if "model runtime" not in parts:
                    parts.append("model runtime")
        if total:
            parts.append(f"{_fmt_gb(total)} to download")
        elif any(i["kind"] == "missing_model" for i in required_issues) and not unresolved:
            parts.append("downloads")
        if gated:
            parts.append("Hugging Face license")
        if node_count:
            parts.append(f"{node_count} node pack{'s' if node_count != 1 else ''}")
        if unresolved:
            parts.append("no download source known" if unresolved == 1 else f"{unresolved} files without a source")
        return " · ".join(parts) or "needs setup"

    def _workflow(self, slug: str):
        for w in self._workflows:
            if w.tool_info.get("slug") == slug:
                return w
        return None

    async def plan_setup(self, slug: str) -> dict:
        w = self._workflow(slug)
        if w is None:
            raise KeyError(slug)
        downloads, packs, blockers, runtime_plan = [], [], [], []
        issues = list(_required_issues(w))
        pipeline_files = set()
        # Runtime-backed nodes expose dependencies without loader widgets. Probe
        # one worker per remote host so a locally ready workflow can still set up
        # peers whose models/runtime are missing.
        for runtime in self._workflow_runtimes(w):
            if runtime.get("optional"):
                continue
            pipeline_files.update(model["filename"] for model in runtime.get("models", []))
            if not runtime["installed"]:
                runtime_plan.append({**runtime, "target": "local"})
                if not runtime["installable"]:
                    blockers.append({"kind": "runtime", "message": runtime["detail"]})
            for addr, status in await self._peer_runtime_statuses(runtime["id"]):
                if status.get("error"):
                    blockers.append({"kind": "peer", "message": f"Cannot check setup on {addr}: {status['error']}"})
                    continue
                if not status["installed"]:
                    runtime_plan.append({**status, "target": addr})
                    if not status["installable"]:
                        blockers.append({"kind": "runtime", "message": status["detail"]})
                for model in status.get("models", []):
                    if not model["installed"]:
                        issues.append({"kind": "missing_model", "name": model["filename"],
                                       "folder": model["folder"], "peer": addr})
        seen_files = set()
        for i in issues:
            if i["kind"] == "missing_model":
                fname = i["name"]
                if fname in seen_files:
                    continue
                seen_files.add(fname)
                src = resolve.resolve_source(fname, w.model_hints)
                # Live COMBO→folder match is ground truth; manifest/hint is the fallback.
                folder = i.get("folder") or (src or {}).get("folder")
                dest = resolve.dest_path_for(fname, folder)
                entry = {"filename": fname, "folder": folder, "dest_path": dest, "resolved": bool(src),
                         **({k: src.get(k) for k in ("url", "size", "sha256", "gated", "license_url", "repo", "via")} if src else {})}
                if dest and os.path.exists(dest):
                    entry["already_present"] = True
                if fname in pipeline_files:
                    entry["peers"] = sorted({issue["peer"] for issue in issues
                                             if issue.get("name") == fname and issue.get("peer")})
                downloads.append(entry)
                if not src:
                    blockers.append({"kind": "no_source", "filename": fname, "folder": folder})
            elif i["kind"] == "missing_checkpoint":
                blockers.append({"kind": "no_source", "filename": f"a checkpoint matching {i['name']}", "folder": "checkpoints"})
            elif i["kind"] == "missing_node":
                pack = await nodepacks.lookup_pack(i["name"])
                if pack:
                    if not any(p["url"] == pack["url"] for p in packs):
                        packs.append({"class_type": i["name"], "url": pack["url"], "title": pack["title"],
                                      "installed": nodepacks.pack_installed(pack["url"]),
                                      "installable": nodepacks.has_manager(),
                                      "manual": nodepacks.manual_instructions(pack["url"])})
                else:
                    blockers.append({"kind": "unknown_node", "class_type": i["name"]})
        # Probe HF for gated / token needs on the resolved HF downloads
        hf_needs_token, hf_license = False, []
        probes = [d for d in downloads if d.get("resolved") and "huggingface.co" in (d.get("url") or "") and (not d.get("already_present") or d.get("peers"))]
        if probes:
            results = await asyncio.gather(*[probe_hf(d["url"]) for d in probes], return_exceptions=True)
            for d, r in zip(probes, results):
                if isinstance(r, Exception) or not isinstance(r, dict):
                    continue
                if r.get("size") and not d.get("size"):
                    d["size"] = r["size"]
                d["probe"] = r
                if r.get("needs_token"):
                    hf_needs_token = True
                elif r.get("gated"):
                    hf_license.append({"repo": d.get("repo"), "license_url": d.get("license_url") or (f"https://huggingface.co/{d['repo']}" if d.get("repo") else None)})
        if hf_needs_token:
            blockers.append({"kind": "hf_token", "repos": sorted({d.get("repo") for d in probes if d.get("probe", {}).get("needs_token") and d.get("repo")}),
                             "license_url": next((d.get("license_url") or f"https://huggingface.co/{d['repo']}" for d in probes if d.get("probe", {}).get("needs_token") and d.get("repo")), None)})
        for lic in hf_license:
            if not any(b.get("kind") == "hf_license" and b.get("repo") == lic["repo"] for b in blockers):
                blockers.append({"kind": "hf_license", **lic})
        total = sum((d.get("size") or 0) for d in downloads if not d.get("already_present") or d.get("peers"))
        free = None
        for d in downloads:
            if d.get("dest_path"):
                try:
                    path = os.path.dirname(d["dest_path"])
                    free = shutil.disk_usage(path if os.path.isdir(path) else resolve.model_dirs()[0]).free
                    break
                except Exception:
                    pass
        return {
            "slug": slug, "name": w.tool_info.get("display_name") or slug,
            "downloads": downloads, "packs": packs, "runtimes": runtime_plan, "blockers": blockers,
            "total_size": total, "free_space": free,
            "targets": self._download_targets(),
            "hf_token_set": bool(credentials.hf_token()),
            "in_progress": any(o.group == f"setup:{slug}" for o in self.ops.active()),
        }

    def _download_targets(self) -> List[str]:
        """Distinct hosts that need their own copy (local + each remote host)."""
        hosts = ["local"]
        for s in self.instances.statuses:
            if not s.local:
                h = s.addr.rsplit(":", 1)[0]
                if h not in hosts:
                    hosts.append(h)
        return hosts

    async def start_setup(self, slug: str, hf_token: Optional[str] = None, extra_sources: Optional[dict] = None) -> dict:
        if hf_token:
            credentials.set_hf_token(hf_token)
        if extra_sources:
            for fname, url in extra_sources.items():
                if url:
                    resolve.remember_user_source(fname, url, None)
        plan = await self.plan_setup(slug)
        group = f"setup:{slug}"
        queued = []
        for d in plan["downloads"]:
            if not d.get("resolved") or not d.get("dest_path"):
                continue
            if not d.get("already_present"):
                op = self.downloads.enqueue(
                    filename=d["filename"], url=d["url"], dest_path=d["dest_path"], size=d.get("size"),
                    sha256=d.get("sha256"), gated=bool(d.get("gated")), license_url=d.get("license_url"),
                    repo=d.get("repo"), group=group, workflows=[slug],
                )
                queued.append(op.id)
            elif not d.get("peers"):
                continue
            queued.extend(await self._fanout_download(d, slug))
        for runtime in plan["runtimes"]:
            if not runtime["installable"]:
                continue
            op = self.start_runtime_install(runtime["id"], slug, runtime["target"])
            if op:
                queued.append(op.id)
        for p in plan["packs"]:
            if p["installed"] or not p["installable"]:
                continue
            existing = self.ops.find("install_node", url=p["url"])
            if existing:
                queued.append(existing.id)
                continue
            op = self.ops.create("install_node", f"Install {p['title']}", meta={"url": p["url"], "workflows": [slug]}, group=group)
            queued.append(op.id)
            asyncio.create_task(self._run_install(op))
        self.log(f"setup started for {slug}: {len(queued)} operation(s)")
        return {"queued": queued, "plan": plan}

    async def _fanout_download(self, d: dict, slug: str):
        """Ask remote-host peers (other machines running the plugin) to fetch the same file."""
        hosts = set()
        queued = []
        for s in self.instances.statuses:
            if s.local or not s.healthy:
                continue
            if "peers" in d and s.addr not in d["peers"]:
                continue
            host = s.addr.rsplit(":", 1)[0]
            if host in hosts:
                continue
            hosts.add(host)
            existing = self.ops.find("peer_download", target=s.addr, filename=d["filename"])
            if existing:
                queued.append(existing.id)
                continue
            request = {"filename": d["filename"], "url": d["url"], "folder": d.get("folder"), "size": d.get("size"),
                       "sha256": d.get("sha256"), "gated": d.get("gated"), "license_url": d.get("license_url"),
                       "repo": d.get("repo"), "group": f"setup:{slug}", "workflows": [slug]}
            op = self.ops.create("peer_download", f"{d['filename']} on {s.addr}",
                                 meta={"target": s.addr, **request}, group=f"setup:{slug}")
            self._start_setup_task(self._run_peer_download(op))
            queued.append(op.id)
        return queued

    async def _run_peer_download(self, op):
        self.ops.update(op, state=STATE_RUNNING, error=None, error_kind=None, fix=None)
        try:
            session = await self._get_session()
            async with session.post(f"http://{op.meta['target']}/stp-v1/manage/api/downloads", json=op.meta,
                                    timeout=aiohttp.ClientTimeout(total=15)) as response:
                response.raise_for_status()
                result = await response.json()
            await self._wait_peer_operation(op, result["operation"])
            self.ops.update(op, state=STATE_DONE, detail="Downloaded on worker", progress=1)
        except Exception as error:
            self.ops.update(op, state=STATE_FAILED, error=str(error), error_kind="other", fix={"action": "retry"})
        finally:
            self.ops.save()
        if op.state == STATE_DONE:
            await self._refresh_setup()

    def _workflow_runtimes(self, workflow):
        from audio_runtime import MOSS_RUNTIME
        from ..discovery import _default_optional_switch_nodes
        optional_nodes = _default_optional_switch_nodes(workflow.api_prompt)
        matching = [str(node_id) for node_id, node in workflow.api_prompt.items()
                    if node.get("class_type") == "StimmaMossSoundEffect"]
        if not matching:
            return []
        return [{**runtimes.status(MOSS_RUNTIME), "optional": all(node_id in optional_nodes for node_id in matching)}]

    async def _peer_runtime_statuses(self, runtime_id):
        peers = {}
        for instance in self.instances.statuses:
            if instance.local:
                continue
            host = instance.addr.rsplit(":", 1)[0]
            if host not in peers or instance.healthy:
                peers[host] = instance.addr

        async def check(addr):
            try:
                session = await self._get_session()
                async with session.get(f"http://{addr}/stp-v1/manage/api/runtimes/{runtime_id}",
                                       timeout=aiohttp.ClientTimeout(total=10)) as response:
                    if response.status != 200:
                        raise RuntimeError(f"HTTP {response.status}; update the connector on this worker")
                    result = await response.json()
                    if result.get("id") != runtime_id or "installed" not in result:
                        raise RuntimeError("Invalid runtime status")
                    return addr, result
            except Exception as error:
                return addr, {"error": str(error) or "Worker is unreachable"}

        return await asyncio.gather(*(check(addr) for addr in peers.values()))

    def start_runtime_install(self, runtime_id, slug=None, target="local"):
        from audio_runtime import runtime_status
        status = runtime_status(runtime_id)  # Reject unknown IDs; never install a supplied URL.
        if target == "local" and status["installed"]:
            return None
        if target == "local" and not status["installable"]:
            raise ValueError(status["detail"])
        existing = self.ops.find("install_runtime", runtime_id=runtime_id, target=target)
        if existing:
            return existing
        op = self.ops.create("install_runtime", f"Install {status['title']}" + (f" on {target}" if target != "local" else ""),
                             meta={"runtime_id": runtime_id, "target": target, "workflows": [slug] if slug else []},
                             group=f"setup:{slug}" if slug else None)
        self._start_setup_task(self._run_runtime_install(op))
        return op

    async def _run_runtime_install(self, op: Operation):
        self.ops.update(op, state=STATE_RUNNING, error=None, error_kind=None, fix=None)
        lines = []

        def log(line):
            lines.append(line)
            del lines[:-10]
            self.ops.update(op, detail=line[:160])

        try:
            target = op.meta.get("target", "local")
            if target == "local":
                await runtimes.install(op.meta["runtime_id"], log)
            else:
                await self._install_peer_runtime(op)
            self.ops.update(op, state=STATE_DONE, detail="Runtime ready")
        except Exception as error:
            self.ops.update(op, state=STATE_FAILED, error=str(error) + ("\n" + "\n".join(lines[-3:]) if lines else ""),
                            error_kind="other", fix={"action": "retry"})
        finally:
            self.ops.save()
        if op.state == STATE_DONE:
            await self._refresh_setup()

    async def _install_peer_runtime(self, op):
        session = await self._get_session()
        base = f"http://{op.meta['target']}/stp-v1/manage/api"
        timeout = aiohttp.ClientTimeout(total=15)
        async with session.post(f"{base}/runtimes/{op.meta['runtime_id']}/install",
                                json={"slug": next(iter(op.meta.get("workflows") or []), None)}, timeout=timeout) as response:
            if response.status != 200:
                raise RuntimeError(f"Worker declined runtime setup: HTTP {response.status}")
            result = await response.json()
        remote = result.get("operation")
        if remote is None and result.get("ready"):
            return
        if not remote or not remote.get("id"):
            raise RuntimeError("Worker returned no runtime setup operation")
        await self._wait_peer_operation(op, remote)

    async def _wait_peer_operation(self, op, remote):
        session = await self._get_session()
        base = f"http://{op.meta['target']}/stp-v1/manage/api"
        timeout = aiohttp.ClientTimeout(total=15)
        op.meta["peer_operation_id"] = remote["id"]
        self.ops.save()
        # Track the peer in our Activity too, rather than marking dispatch done.
        deadline = time.monotonic() + 6 * 60 * 60
        while True:
            if remote["state"] == STATE_DONE:
                return
            if remote["state"] in (STATE_FAILED, "cancelled", STATE_PAUSED):
                raise RuntimeError(remote.get("error") or f"Worker setup {remote['state']}")
            if time.monotonic() >= deadline:
                raise RuntimeError("Worker setup timed out")
            self.ops.update(op, detail=remote.get("detail") or "Preparing dependencies on worker",
                            progress=remote.get("progress"))
            await asyncio.sleep(2)
            async with session.get(f"{base}/activity", timeout=timeout) as response:
                response.raise_for_status()
                activity = await response.json()
            remote = next((item for item in activity.get("operations", []) if item["id"] == remote["id"]), None)
            if remote is None:
                raise RuntimeError("Worker setup operation is no longer available; retry to check setup")

    async def _run_install(self, op: Operation):
        self.ops.update(op, state=STATE_RUNNING, detail=None)
        lines: List[str] = []

        def _log(line: str):
            lines.append(line)
            del lines[:-50]
            self.log(f"[install {op.meta.get('url','')}] {line}")
            self.ops.update(op, detail=line[:120])

        try:
            await nodepacks.install_pack(op.meta["url"], _log)
            self._restart_needed.append(f"install:{op.meta['url']}")
            self.ops.update(op, state=STATE_DONE, detail="Installed · restart to load")
            self.ops.save()
            await self.provider.push_state(force=True)
        except Exception as e:
            self.ops.update(op, state=STATE_FAILED, error=str(e), error_kind="other",
                            fix={"action": "manual", "command": nodepacks.manual_instructions(op.meta["url"])})
            self.ops.save()
            self.log(f"install failed: {e}")

    # ------------------------------------------------------------------ ComfyUI-Manager capability
    def comfyui_manager_status(self) -> dict:
        op = next((o for o in self.ops.all() if o.kind == "install_manager"), None)
        restart_needed = "comfyui-manager" in self._restart_needed
        if restart_needed:
            state = "restart_needed"
        elif nodepacks.has_manager():
            state = "ready"
        elif op and op.state in (STATE_QUEUED, STATE_RUNNING):
            state = "installing"
        elif op and op.state == STATE_FAILED:
            state = "failed"
        else:
            state = "missing"
        return {
            "installed": nodepacks.has_manager(),
            "version": nodepacks.manager_version(),
            "state": state,
            "operation": op.to_dict() if op else None,
        }

    async def start_manager_install(self) -> dict:
        if nodepacks.has_manager():
            return {"ok": True, "manager": self.comfyui_manager_status()}
        existing = self.ops.find("install_manager")
        if existing:
            return {"ok": True, "operation": existing.to_dict(), "manager": self.comfyui_manager_status()}
        op = self.ops.create("install_manager", "Install ComfyUI-Manager")
        asyncio.create_task(self._run_manager_install(op))
        return {"ok": True, "operation": op.to_dict(), "manager": self.comfyui_manager_status()}

    async def _run_manager_install(self, op: Operation):
        self.ops.update(op, state=STATE_RUNNING, detail="Downloading")

        def _log(line: str):
            self.log(f"[install manager] {line}")
            self.ops.update(op, detail=str(line)[:120])

        try:
            await nodepacks.install_manager(_log)
            if "comfyui-manager" not in self._restart_needed:
                self._restart_needed.append("comfyui-manager")
            self.ops.update(op, state=STATE_DONE, detail="Installed · restart to enable")
            self.ops.save()
            await self.provider.push_state(force=True)
        except Exception as e:
            self.ops.update(op, state=STATE_FAILED, error=str(e), error_kind="other", fix={"action": "retry"})
            self.ops.save()
            await self.provider.notify(
                id="comfyui-manager-install-failed", level="error",
                title="ComfyUI-Manager install failed", body=str(e),
                action="manage", anchor="overview",
            )

    # ------------------------------------------------------------------ activity
    def activity(self) -> dict:
        return {"operations": [o.to_dict() for o in self.ops.all()],
                "restart_needed": self.restart_reasons()}

    # ------------------------------------------------------------------ restart / update
    async def restart(self, scope: str = "all") -> dict:
        """Restart ComfyUI. Peers first (via their manage API), then ourselves via execv."""
        self.log(f"restart requested: {scope}")
        op = self.ops.create("restart", "Restart ComfyUI", meta={"scope": scope})
        self.ops.update(op, state=STATE_RUNNING, detail=None)
        peers = []
        for s in self.instances.statuses:
            # Skip ourselves: the instance whose port matches this process
            if self._is_self(s.addr):
                continue
            peers.append(s.addr)
        for addr in peers:
            try:
                sess = await self._get_session()
                async with sess.post(f"http://{addr}/stp-v1/manage/api/restart", json={"scope": "self"}) as r:
                    self.log(f"restart {addr}: HTTP {r.status}")
            except Exception as e:
                self.log(f"restart {addr}: {e}")
        self._restart_needed.clear()
        self.ops.update(op, state=STATE_DONE, detail="Restarted")
        self.ops.save()
        asyncio.get_event_loop().call_later(0.6, self._execv_self)
        return {"ok": True, "peers": peers}

    def restart_self_only(self) -> dict:
        self._restart_needed.clear()
        asyncio.get_event_loop().call_later(0.4, self._execv_self)
        return {"ok": True}

    def _is_self(self, addr: str) -> bool:
        try:
            from server import PromptServer
            port = int(PromptServer.instance.port)
        except Exception:
            return False
        return is_local_addr(addr) and addr.endswith(f":{port}")

    def _execv_self(self):
        self.log("exec restart")
        try:
            sys.stdout.flush(); sys.stderr.flush()
        except Exception:
            pass
        argv = [sys.executable] + sys.argv
        if sys.platform == "win32":
            # execv on Windows spawns detached; use the same trick ComfyUI-Manager does.
            import subprocess
            subprocess.Popen(argv, cwd=os.getcwd())
            os._exit(0)
        os.execv(sys.executable, argv)

    async def apply_update(self) -> dict:
        op = self.ops.create("update", "Update ComfyUI-Stimma")
        self.ops.update(op, state=STATE_RUNNING, detail=None)
        try:
            await updater.apply_update(lambda l: self.ops.update(op, detail=str(l)[:120]))
            self.ops.update(op, state=STATE_DONE, detail="Updated · restarting")
            self.ops.save()
            await self.provider.push_state(force=True)
            await self.restart()
            return {"ok": True, "restarting": True}
        except Exception as e:
            self.ops.update(op, state=STATE_FAILED, error=str(e), error_kind="other", fix={"action": "retry"})
            self.ops.save()
            return {"ok": False, "error": str(e)}

    # ------------------------------------------------------------------ settings
    def settings_view(self) -> dict:
        return {
            "credentials": credentials.summary(),
            "instances": [s.to_dict() for s in self.instances.statuses],
            "comfyui_manager": self.comfyui_manager_status(),
            "config_path": str(credentials.CONFIG_PATH),
        }

    def dismiss_failure(self, op_id: str):
        self._dismissed_failures.add(op_id)

    async def workflow_detail(self, slug: str) -> dict:
        """Every dependency of one workflow, present or not, with size."""
        from .. import discovery
        w = self._workflow(slug)
        if w is None:
            raise KeyError(slug)
        oi = self.provider.object_info or {}
        missing_names = {i.get("name") for i in (w.issues or []) if i.get("kind") in ("missing_model", "missing_checkpoint")}
        optional_nodes = discovery._default_optional_switch_nodes(w.api_prompt)
        models = []
        seen = set()
        workflow_runtimes = self._workflow_runtimes(w)
        if workflow_runtimes:
            from audio_runtime import moss_dependencies
            import folder_paths
            for entry in moss_dependencies(folder_paths.models_dir):
                src = resolve.resolve_source(entry["filename"], w.model_hints) or {}
                models.append({**entry, "optional": workflow_runtimes[0]["optional"],
                               "size": src.get("size"), "source": src.get("repo"), "no_source": not bool(src)})
                seen.add(entry["filename"])
        for node_id, node_data in w.api_prompt.items():
            ct = node_data.get("class_type", "")
            if ct in discovery.ALL_STIMMA_TYPES or ct in discovery._ANNOTATION_NODE_TYPES:
                continue
            input_def = oi.get(ct, {}).get("input", {})
            for name, val in (node_data.get("inputs") or {}).items():
                if not isinstance(val, str) or not val:
                    continue
                if not any(val.lower().endswith(e) for e in discovery._MODEL_EXTENSIONS):
                    continue
                if val in seen:
                    continue
                seen.add(val)
                combo = None
                for cat in ("required", "optional"):
                    sp = input_def.get(cat, {}).get(name)
                    if sp is not None:
                        combo = discovery._extract_combo_values_for_validation(sp)
                        break
                installed = bool(combo) and val in combo and val not in missing_names
                folder = discovery._guess_folder(ct, name, combo)
                entry = {"filename": val, "folder": folder, "installed": installed,
                         "optional": str(node_id) in optional_nodes}
                if installed:
                    try:
                        import folder_paths
                        fp = folder_paths.get_full_path(folder, val) if folder else None
                        if fp and os.path.exists(fp):
                            entry["size"] = os.path.getsize(fp)
                    except Exception:
                        pass
                else:
                    src = resolve.resolve_source(val, w.model_hints)
                    if src:
                        entry["size"] = src.get("size")
                        entry["gated"] = bool(src.get("gated"))
                        entry["source"] = src.get("repo") or "url"
                    else:
                        entry["no_source"] = True
                models.append(entry)
        packs = []
        for i in (w.issues or []):
            if i.get("kind") != "missing_node":
                continue
            pack = await nodepacks.lookup_pack(i["name"])
            entry = {"class_type": i["name"], "installed": False,
                     "optional": bool(i.get("optional"))}
            if pack:
                entry.update({"title": pack["title"], "url": pack["url"]})
            packs.append(entry)
        return {
            "slug": slug,
            "name": w.tool_info.get("display_name") or slug,
            "file": os.path.basename(w.file_path),
            "task_types": w.tool_info.get("task_types") or [],
            "state": "ready" if not w.warnings else "needs_setup",
            "models": sorted(models, key=lambda m: (m["installed"], m["filename"].lower())),
            "packs": packs,
            "runtimes": workflow_runtimes,
            "in_progress": any(o.group == f"setup:{slug}" for o in self.ops.active()),
        }
