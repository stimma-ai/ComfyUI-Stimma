"""Custom node packs: class_type → pack lookup, install via ComfyUI-Manager."""

import asyncio
from importlib import metadata
import json
import logging
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import aiohttp

logger = logging.getLogger(__name__)

_PLUGIN_DIR = Path(__file__).resolve().parent.parent.parent
_CACHE_DIR = _PLUGIN_DIR / ".stimma-manage"
_NODE_MAP_CACHE = _CACHE_DIR / "extension-node-map.json"
_NODE_MAP_URL = "https://raw.githubusercontent.com/ltdrdata/ComfyUI-Manager/main/extension-node-map.json"
_NODE_MAP_TTL = 24 * 3600
_MANAGER_REPO = "https://github.com/ltdrdata/ComfyUI-Manager"

# Newly released or unregistered packs can lag ComfyUI-Manager's extension
# map. Bundled workflows are tested against these exact repositories, so keep
# narrow class-to-pack overrides here instead of leaving setup blocked.
_PACK_OVERRIDES: Dict[str, dict] = {
    "SpectrumApplyMiniMaxH3": {
        "url": "https://github.com/xmarre/ComfyUI-Spectrum-MiniMax-H3",
        "title": "Spectrum for MiniMax H3",
    },
}

for _class_type in (
    "Drama3Loader", "Drama3CodecLoader", "Drama3EncodeVoice", "Drama3Generate",
    "Drama3Decode", "Qwen3ASRLoader", "Qwen3ASRTranscribe",
):
    _PACK_OVERRIDES[_class_type] = {
        "url": "https://github.com/PedroMarinhoDev/ComfyUI-Drama3",
        "title": "Fish Audio Drama 3",
    }

for _class_type in ("FB_Qwen3TTSCustomVoice", "FB_Qwen3TTSVoiceDesign", "FB_Qwen3TTSVoiceClone"):
    _PACK_OVERRIDES[_class_type] = {
        "url": "https://github.com/flybirdxx/ComfyUI-Qwen-TTS",
        "title": "Qwen3-TTS",
    }

# Kandinsky's official packs install by Comfy Registry id: the video pack lives
# in a subfolder of its repository, so a clone of the repo would not load. The
# extension map also attributes these class names to an unrelated pack.
for _class_type in ("LoadKandinskyImageSR", "KandinskyImageSRUpscale"):
    _PACK_OVERRIDES[_class_type] = {"url": "kandinsky-imagesr", "title": "Kandinsky ImageSR 2.0"}
for _class_type in ("Kandinsky6SRVAELoader", "Kandinsky6LatentUpscalerLoader", "Kandinsky6VSRUpscale"):
    _PACK_OVERRIDES[_class_type] = {"url": "kandinsky6-sr", "title": "Kandinsky6 SR"}

_node_map: Dict[str, Any] = {"loaded_at": 0, "by_class": {}}


def comfy_base_path() -> Optional[str]:
    try:
        import folder_paths
        return folder_paths.base_path
    except Exception:
        return None


def manager_dir() -> Optional[Path]:
    base = comfy_base_path()
    if not base:
        return None
    for name in ("ComfyUI-Manager", "comfyui-manager"):
        p = Path(base) / "custom_nodes" / name
        if (p / "cm-cli.py").exists():
            return p
    # Desktop installs Manager as a Python distribution rather than a node pack.
    # Read its metadata without importing it: importing Manager registers routes.
    try:
        dist = metadata.distribution("comfyui-manager")
        package = Path(dist.locate_file("comfyui_manager"))
        cli = Path(dist.locate_file("cm_cli/__main__.py"))
        if package.is_dir() and cli.is_file():
            return package
    except metadata.PackageNotFoundError:
        pass
    return None


def has_manager() -> bool:
    """Whether the cm-cli integration used by this manager is available."""
    return manager_dir() is not None


def manager_version() -> Optional[str]:
    md = manager_dir()
    if md is None:
        return None
    if not (md / "cm-cli.py").is_file():
        try:
            return metadata.version("comfyui-manager")
        except metadata.PackageNotFoundError:
            return None
    try:
        import tomllib
        data = tomllib.loads((md / "pyproject.toml").read_text())
        value = data.get("project", {}).get("version")
        return str(value) if value else None
    except Exception:
        return None


async def install_manager(log) -> Path:
    """Install ComfyUI-Manager using its documented git-clone layout."""
    existing = manager_dir()
    if existing is not None:
        return existing
    base = comfy_base_path()
    if not base:
        raise RuntimeError("Could not find the ComfyUI directory")
    custom_nodes = Path(base) / "custom_nodes"
    custom_nodes.mkdir(parents=True, exist_ok=True)
    target = custom_nodes / "comfyui-manager"
    if target.exists():
        raise RuntimeError(f"{target} exists but is not a valid ComfyUI-Manager installation")

    # Clone to a private sibling and rename only after git succeeds, so an
    # interrupted install never leaves a directory that looks installed.
    temp = custom_nodes / f".stimma-manager-install-{os.getpid()}"
    if temp.exists():
        raise RuntimeError(f"Temporary install path already exists: {temp}")
    cmd = ["git", "clone", "--depth", "1", _MANAGER_REPO, str(temp)]
    log("Downloading ComfyUI-Manager")
    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd, cwd=str(custom_nodes),
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
        )
        assert proc.stdout
        while True:
            line = await proc.stdout.readline()
            if not line:
                break
            text = line.decode(errors="replace").rstrip()
            if text:
                log(text)
        rc = await proc.wait()
        if rc != 0:
            raise RuntimeError(f"git clone exited with code {rc}")
        os.replace(temp, target)
        log("Installed ComfyUI-Manager")
        return target
    except Exception:
        if temp.exists():
            shutil.rmtree(temp, ignore_errors=True)
        raise


def _index_map(raw: dict) -> Dict[str, dict]:
    """extension-node-map.json: {repo_url: [[class,...], {title_aux, ...}]} → class → {url, title}."""
    by_class = {}
    for url, val in raw.items():
        try:
            classes, meta = val[0], (val[1] if len(val) > 1 else {})
        except Exception:
            continue
        for c in classes:
            by_class.setdefault(c, {"url": url, "title": meta.get("title_aux") or url.rstrip("/").split("/")[-1]})
    return by_class


async def _ensure_node_map() -> Dict[str, dict]:
    now = time.time()
    if _node_map["by_class"] and now - _node_map["loaded_at"] < _NODE_MAP_TTL:
        return _node_map["by_class"]
    # Local Manager copy first (ships in the repo), then our own cached fetch.
    md = manager_dir()
    candidates = []
    if md:
        candidates.append(md / "extension-node-map.json")
    candidates.append(_NODE_MAP_CACHE)
    raw = None
    for c in candidates:
        try:
            if not c.exists():
                continue
            if c == _NODE_MAP_CACHE and now - c.stat().st_mtime > _NODE_MAP_TTL:
                continue
            raw = json.loads(c.read_text())
            break
        except Exception:
            continue
    if raw is None:
        try:
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=20)) as s:
                async with s.get(_NODE_MAP_URL) as r:
                    if r.status == 200:
                        text = await r.text()
                        raw = json.loads(text)
                        _CACHE_DIR.mkdir(parents=True, exist_ok=True)
                        _NODE_MAP_CACHE.write_text(text)
        except Exception:
            logger.debug("node map fetch failed", exc_info=True)
    if raw:
        _node_map["by_class"] = _index_map(raw)
        _node_map["loaded_at"] = now
    return _node_map["by_class"]


async def lookup_pack(class_type: str) -> Optional[dict]:
    if class_type in _PACK_OVERRIDES:
        return dict(_PACK_OVERRIDES[class_type])
    m = await _ensure_node_map()
    return m.get(class_type)


def installed_pack_names() -> List[str]:
    base = comfy_base_path()
    if not base:
        return []
    cn = Path(base) / "custom_nodes"
    try:
        return sorted(p.name for p in cn.iterdir() if p.is_dir() and not p.name.startswith((".", "__")))
    except OSError:
        return []


def pack_installed(url: str) -> bool:
    name = url.rstrip("/").split("/")[-1]
    if name.endswith(".git"):
        name = name[:-4]
    names = {n.lower() for n in installed_pack_names()}
    return name.lower() in names


def python_exe() -> str:
    return sys.executable


async def install_pack(url: str, log) -> None:
    """Install a node pack with cm-cli (Manager's CLI, same venv). Raises on failure."""
    md = manager_dir()
    if md is None:
        raise RuntimeError("ComfyUI-Manager is not installed")
    base = comfy_base_path() or str(md.parent.parent)
    cli = [str(md / "cm-cli.py")] if (md / "cm-cli.py").is_file() else ["-m", "cm_cli"]
    cmd = [python_exe(), *cli, "install", url]
    env = dict(os.environ)
    env.setdefault("COMFYUI_PATH", base)
    log(f"$ {' '.join(cmd)}")
    proc = await asyncio.create_subprocess_exec(
        *cmd, cwd=base, env=env,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
    )
    assert proc.stdout
    while True:
        line = await proc.stdout.readline()
        if not line:
            break
        log(line.decode(errors="replace").rstrip())
    rc = await proc.wait()
    if rc != 0:
        raise RuntimeError(f"cm-cli exited with code {rc}")


def manual_instructions(url: str) -> str:
    if "/" not in url:  # a Comfy Registry id, not a repository
        return f"comfy node registry-install {url}"
    base = comfy_base_path() or "<ComfyUI>"
    return f"cd {os.path.join(base, 'custom_nodes')} && git clone {url}"
