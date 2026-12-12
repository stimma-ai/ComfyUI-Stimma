"""Multi-instance ComfyUI client for load balancing across GPUs."""

import uuid
import json
import logging
import os
import asyncio
import tempfile
import time
from contextlib import asynccontextmanager
from typing import List, Dict, Any, Optional, AsyncIterator

import aiohttp
from yarl import URL

logger = logging.getLogger(__name__)


def parse_addresses(addresses) -> List[str]:
    """Parse various address input formats into a list of individual addresses.

    Handles: list, single string, comma-separated, port ranges (host:8188-8191).
    """
    if isinstance(addresses, str):
        addresses = [addr.strip() for addr in addresses.split(",")]
    elif not isinstance(addresses, list):
        addresses = [str(addresses)]

    expanded = []
    for addr in addresses:
        if ":" not in addr:
            expanded.append(addr)
            continue
        host, port_spec = addr.rsplit(":", 1)
        if "-" in port_spec:
            start, end = map(int, port_spec.split("-"))
            expanded.extend(f"{host}:{port}" for port in range(start, end + 1))
        else:
            expanded.append(addr)

    return expanded


class SingleComfy:
    """Client for a single ComfyUI instance."""

    def __init__(self, addr: str):
        self.addr = addr
        self.client_id = str(uuid.uuid4())
        self._session: Optional[aiohttp.ClientSession] = None
        # Liveness, maintained by the manager's instance monitor. Unhealthy
        # instances are skipped by Comfy.acquire() while a healthy one exists.
        self.healthy: bool = True
        # When a job last found this instance unreachable (time.monotonic()).
        self.unreachable_at: float = 0.0

    async def _get_session(self) -> aiohttp.ClientSession:
        """Get (or lazily create) a keep-alive HTTP session for this instance.

        Reusing one session across requests keeps the TCP connection to ComfyUI
        warm instead of doing a fresh connect/teardown on every /prompt,
        /history, /object_info and /upload call. Created lazily so it binds to
        the running STP event loop.
        """
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(auto_decompress=False)
        return self._session

    async def _request(self, method: str, path: str, **kwargs) -> Any:
        """Make an HTTP request to the ComfyUI server."""
        session = await self._get_session()
        url = f"http://{self.addr}{path}"
        async with session.request(method, url, **kwargs) as resp:
            if resp.status != 200:
                error_text = await resp.text()
                raise RuntimeError(
                    f"ComfyUI {method} {path} failed ({resp.status}): {error_text}"
                )
            raw = await resp.read()
            try:
                return json.loads(raw.decode("utf-8"))
            except (json.JSONDecodeError, UnicodeDecodeError):
                return raw

    async def queue_prompt(
        self, prompt: Dict[str, Any], preview_frames: bool = True
    ) -> Dict[str, Any]:
        """Queue a workflow prompt for execution.

        preview_frames=False asks ComfyUI not to decode previews at all for
        this prompt. That matters: the decode runs per sampler step on the GPU
        worker, so suppressing only the delivery would leave the cost in place
        while nothing consumes it.
        """
        # preview_method is applied per-prompt by ComfyUI's executor
        # (set_preview_method(extra_data.get("preview_method")) resets the
        # global setting on EVERY execution, so a startup-time override alone
        # is wiped). taesd uses tiny-VAE decoders from models/vae_approx when
        # present and falls back to latent2rgb otherwise.
        data = json.dumps({
            "prompt": prompt,
            "client_id": self.client_id,
            "extra_data": {
                "preview_method": "taesd" if preview_frames else "none",
                # Marks the prompt as ours. The sampling process is usually a
                # DIFFERENT ComfyUI instance than the one hosting this server,
                # so the previewer there has no other way to tell our jobs from
                # ones the user started in their own browser.
                "stimma_preview": bool(preview_frames),
            },
        })
        result = await self._request(
            "POST", "/prompt",
            data=data,
            headers={"Content-Type": "application/json"},
        )
        # Check for validation/prompt errors in response body
        if "error" in result:
            error_info = result["error"]
            if isinstance(error_info, dict):
                error_msg = error_info.get("message", str(error_info))
            else:
                error_msg = str(error_info)
            node_errors = result.get("node_errors", {})
            if node_errors:
                # Summarize first few node errors
                details = []
                for nid, nerr in list(node_errors.items())[:3]:
                    errs = nerr.get("errors", []) if isinstance(nerr, dict) else []
                    for e in errs[:1]:
                        details.append(
                            f"node #{nid}: {e.get('message', str(e))}"
                        )
                if details:
                    error_msg += " — " + "; ".join(details)
            raise RuntimeError(f"ComfyUI prompt validation error: {error_msg}")
        if not result.get("prompt_id"):
            raise RuntimeError(f"ComfyUI response missing prompt_id: {result}")
        logger.debug(f"Queued prompt {result['prompt_id']} on {self.addr}")
        return result

    async def get_history(self, prompt_id: str) -> Dict[str, Any]:
        """Get execution history for a prompt."""
        return await self._request("GET", f"/history/{prompt_id}")

    async def delete_history(self, prompt_id: str) -> None:
        """Delete a prompt's history entry (holds prompt text + output refs)."""
        await self._request("POST", "/history", json={"delete": [prompt_id]})

    async def get_object_info(self) -> Dict[str, Any]:
        """Get available nodes, models, samplers, etc."""
        return await self._request("GET", "/object_info")

    async def upload_image(
        self, image_path: str, image_type: str = "input", overwrite: bool = True
    ) -> str:
        """Upload an image to ComfyUI's input directory."""
        from pathlib import Path

        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image file not found: {image_path}")

        filename = Path(image_path).name

        session = await self._get_session()
        with open(image_path, "rb") as f:
            form_data = aiohttp.FormData()
            form_data.add_field("image", f, filename=filename, content_type="image/png")
            form_data.add_field("type", image_type)
            form_data.add_field("overwrite", str(overwrite).lower())

            async with session.post(
                f"http://{self.addr}/upload/image", data=form_data
            ) as resp:
                if resp.status != 200:
                    error_text = await resp.text()
                    raise RuntimeError(f"Image upload failed ({resp.status}): {error_text}")
                raw = await resp.read()
                response = json.loads(raw.decode("utf-8"))
                return response.get("name", filename)

    async def upload_video(self, video_path: str, overwrite: bool = True) -> str:
        return await self.upload_file(video_path, overwrite=overwrite)

    async def upload_file(self, video_path: str, overwrite: bool = True) -> str:
        """Upload opaque bytes through ComfyUI's generic file endpoint."""
        from pathlib import Path

        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Video file not found: {video_path}")

        filename = Path(video_path).name
        ext = Path(video_path).suffix.lower()
        content_type_map = {
            ".mp4": "video/mp4", ".webm": "video/webm",
            ".mov": "video/quicktime", ".avi": "video/x-msvideo",
        }
        content_type = content_type_map.get(ext, "application/octet-stream")

        session = await self._get_session()
        with open(video_path, "rb") as f:
            form_data = aiohttp.FormData()
            form_data.add_field("image", f, filename=filename, content_type=content_type)
            form_data.add_field("type", "input")
            form_data.add_field("overwrite", str(overwrite).lower())

            async with session.post(
                f"http://{self.addr}/upload/image", data=form_data
            ) as resp:
                if resp.status != 200:
                    error_text = await resp.text()
                    raise RuntimeError(f"Video upload failed ({resp.status}): {error_text}")
                raw = await resp.read()
                response = json.loads(raw.decode("utf-8"))
                return response.get("name", filename)

    async def upload_audio(self, audio_path: str, overwrite: bool = True) -> str:
        """Upload an audio file to ComfyUI's input directory."""
        from pathlib import Path

        if not os.path.exists(audio_path):
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        filename = Path(audio_path).name
        ext = Path(audio_path).suffix.lower()
        content_type_map = {
            ".wav": "audio/wav", ".mp3": "audio/mpeg", ".m4a": "audio/mp4",
            ".flac": "audio/flac", ".ogg": "audio/ogg", ".opus": "audio/opus",
        }
        content_type = content_type_map.get(ext, "audio/wav")

        session = await self._get_session()
        with open(audio_path, "rb") as f:
            form_data = aiohttp.FormData()
            # /upload/image takes every input file type under the "image" field.
            form_data.add_field("image", f, filename=filename, content_type=content_type)
            form_data.add_field("type", "input")
            form_data.add_field("overwrite", str(overwrite).lower())

            async with session.post(
                f"http://{self.addr}/upload/image", data=form_data
            ) as resp:
                if resp.status != 200:
                    error_text = await resp.text()
                    raise RuntimeError(f"Audio upload failed ({resp.status}): {error_text}")
                raw = await resp.read()
                response = json.loads(raw.decode("utf-8"))
                return response.get("name", filename)

    async def interrupt(self) -> bool:
        """Interrupt current execution."""
        try:
            session = await self._get_session()
            async with session.post(f"http://{self.addr}/interrupt") as resp:
                return resp.status == 200
        except aiohttp.ClientError:
            return False

    async def cancel_prompt(self, prompt_id: str) -> None:
        """Cancel only this job, whether it is pending or currently executing."""
        timeout = aiohttp.ClientTimeout(total=10)
        await self._request("POST", "/queue", json={"delete": [prompt_id]}, timeout=timeout)
        await self._request("POST", "/interrupt", json={"prompt_id": prompt_id}, timeout=timeout)
        # Keep the worker lease until the interrupted node has cleaned up its
        # subprocess/GPU allocation. Do not release it while MOSS is still alive.
        for _ in range(50):
            queue = await self._request("GET", "/queue", timeout=timeout)
            if not any(item[1] == prompt_id for item in queue.get("queue_running", []) + queue.get("queue_pending", [])):
                return
            await asyncio.sleep(0.2)
        logger.warning("Prompt %s is still stopping on %s", prompt_id, self.addr)

    async def clear_queue(self) -> bool:
        """Clear all pending prompts."""
        try:
            session = await self._get_session()
            async with session.post(
                f"http://{self.addr}/queue", json={"clear": True}
            ) as resp:
                return resp.status == 200
        except aiohttp.ClientError:
            return False

    async def connect_ws(self, preview_frames: bool = True):
        """Create a websocket connection for progress monitoring.

        preview_frames: declare supports_preview_metadata so ComfyUI streams
        live sampler previews to this socket. Pass False (host disabled
        previews) to skip the declaration — ComfyUI then sends none, and our
        animated video previewer also skips its per-step assembly work.
        """
        session = aiohttp.ClientSession()
        try:
            ws = await session.ws_connect(
                f"http://{self.addr}/ws?clientId={self.client_id}",
                compress=0,
                heartbeat=30.0,
            )
            if preview_frames:
                # Feature-flag handshake: must be the FIRST client message.
                await ws.send_json(
                    {"type": "feature_flags", "data": {"supports_preview_metadata": True}}
                )
        except Exception:
            await session.close()
            raise
        ws._session = session  # attach so we can close it later
        return ws


def _host_port(addr: str):
    """(host, port) the way aiohttp reports a connection to `addr`."""
    url = URL(f"http://{addr}")
    return url.raw_host, url.port


def is_unreachable_error(exc: BaseException, addr: str) -> bool:
    """True when `exc` says the ComfyUI instance at `addr` can't be reached.

    Only a failed connection to that instance counts (refused, no route): the
    request never reached ComfyUI, so the job can run on another instance.
    Failures talking to anything else (e.g. Stimma's asset endpoint) don't.
    """
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if isinstance(exc, aiohttp.ClientConnectorError):
            if (exc.host, exc.port) == _host_port(addr):
                return True
        exc = exc.__cause__ or exc.__context__
    return False


class Comfy:
    """Multi-instance ComfyUI client.

    Exposes an `acquire()` context manager that hands out a `SingleComfy`
    instance for the full lifetime of a job (uploads → queue → monitor →
    capture). The instance is returned to the pool when the context exits,
    so the next job in line picks a *truly* idle GPU instead of dispatching
    based on POST latency.

    Instances marked down (by the instance monitor, or by a job that could
    not connect) get no work while any instance is healthy: jobs wait for a
    healthy one instead. Only when every instance is down does a job go to a
    down instance, so it fails with a clear error instead of hanging.
    """

    def __init__(self, addresses):
        self.addresses = parse_addresses(addresses)
        self.instances = [SingleComfy(addr) for addr in self.addresses]
        self._idle: List[SingleComfy] = list(self.instances)
        self._changed = asyncio.Event()
        # Called (no args) when a job finds an instance unreachable, so the
        # monitor can confirm and report it right away.
        self.on_unreachable = None
        # Called (no args) whenever an instance is leased or returned.
        self.on_lease_change = None
        logger.info(
            f"ComfyUI client initialized with {len(self.instances)} instance(s): {self.addresses}"
        )

    @property
    def healthy_count(self) -> int:
        return sum(1 for i in self.instances if i.healthy)

    @property
    def in_use(self) -> int:
        return len(self.instances) - len(self._idle)

    @property
    def capacity(self) -> int:
        """Jobs that can run at once right now: the healthy instances."""
        return self.healthy_count

    def set_healthy(self, instance: SingleComfy, healthy: bool) -> None:
        if instance.healthy != healthy:
            instance.healthy = healthy
            self._changed.set()

    def mark_unreachable(self, instance: SingleComfy) -> None:
        """A job could not connect to `instance`: route around it now."""
        logger.warning(f"ComfyUI instance {instance.addr} is unreachable; routing jobs elsewhere")
        instance.unreachable_at = time.monotonic()
        self.set_healthy(instance, False)
        if self.on_unreachable is not None:
            try:
                self.on_unreachable()
            except Exception:
                logger.debug("on_unreachable callback failed", exc_info=True)

    def _pick(self) -> Optional[SingleComfy]:
        for inst in self._idle:
            if inst.healthy:
                return inst
        if self._idle and not any(i.healthy for i in self.instances):
            return self._idle[0]
        return None

    @asynccontextmanager
    async def acquire(self) -> AsyncIterator[SingleComfy]:
        """Acquire an instance for the full duration of a job.

        Blocks until a healthy instance is free. Routes uploads, queueing, and
        monitoring to the same instance, and prevents a second job from
        landing on this instance until the current one finishes.
        """
        if not self.instances:
            raise RuntimeError("No ComfyUI instances configured")
        while True:
            instance = self._pick()
            if instance is not None:
                break
            self._changed.clear()
            await self._changed.wait()
        self._idle.remove(instance)
        self._lease_changed()
        try:
            yield instance
        finally:
            self._idle.append(instance)
            self._changed.set()
            self._lease_changed()

    def _lease_changed(self) -> None:
        if self.on_lease_change is not None:
            try:
                self.on_lease_change()
            except Exception:
                logger.debug("on_lease_change callback failed", exc_info=True)

    async def get_object_info(self) -> Dict[str, Any]:
        """Get object info (samplers/schedulers/models). Uses the first instance.

        All instances are expected to expose equivalent node/model catalogs,
        so it doesn't matter which one we ask.
        """
        if not self.instances:
            raise RuntimeError("No ComfyUI instances configured")
        return await self.instances[0].get_object_info()

    async def interrupt_all(self) -> int:
        """Interrupt all instances. Returns count of successful interrupts."""
        results = await asyncio.gather(
            *[inst.interrupt() for inst in self.instances],
            return_exceptions=True,
        )
        return sum(1 for r in results if r is True)
