"""Ideogram 4.6 reference preparation and edit snapback, matching Ideogram's reference pipeline.

Ideogram 4.6 reads every reference as 32 px tokens (8x VAE downsampling, 4x4
patches) under a budget of 20,480 tokens per prompt, with each side 256-8192 px,
at most 4096x4096 pixels and an aspect ratio of at most 6:1. An edit renders at
the first reference's size floored to the 32 px grid, is resized back to that
size and has its unchanged pixels restored ("snapback"), so it lines up with
the image it edits. Optionally the edit renders at the requested width and
height instead, for a new framing or aspect ratio.
"""

import math

import numpy as np
import torch
import torch.nn.functional as F

GRID = 32  # pixel footprint of one reference token
CANVAS_GRID = 16  # output sides only need multiples of 16
MAX_REFERENCES = 10
MAX_REFERENCE_TOKENS = 20480
MAX_PIXELS = 4096 * 4096
MIN_SIDE, MAX_SIDE = 256, 8192
MAX_ASPECT = 6.0


def _lanczos(image: torch.Tensor, width: int, height: int) -> torch.Tensor:
    """Resize a [1, H, W, C] image with PIL Lanczos on 8-bit, as Ideogram's pipeline does."""
    from PIL import Image

    pixels = (image[0, ..., :3].clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy()
    resized = Image.fromarray(pixels).resize((width, height), Image.Resampling.LANCZOS)
    return torch.from_numpy(np.array(resized)).float().div(255)[None].to(image.device)


def _crop_aspect(image: torch.Tensor) -> torch.Tensor:
    """Center-crop an image wider or taller than 6:1 to 6:1."""
    height, width = int(image.shape[1]), int(image.shape[2])
    if width > MAX_ASPECT * height:
        w = int(MAX_ASPECT * height)
        left = (width - w) // 2
        return image[:, :, left:left + w, :]
    if height > MAX_ASPECT * width:
        h = int(MAX_ASPECT * width)
        top = (height - h) // 2
        return image[:, top:top + h, :, :]
    return image


def fit_size(width: int, height: int, grid: int, scale: float = 1.0):
    """Scale (width, height) into Ideogram's limits and floor both sides to ``grid``.

    Sides end up at least 256 and at most 8192 px with at most 4096x4096 pixels and
    an aspect ratio of at most 6:1 after flooring.
    """
    scale = min(scale, math.sqrt(MAX_PIXELS / (width * height)), MAX_SIDE / max(width, height))
    scale = max(scale, MIN_SIDE / min(width, height))
    w = max(MIN_SIDE, int(width * scale) // grid * grid)
    h = max(MIN_SIDE, int(height * scale) // grid * grid)
    w = min(w, int(MAX_ASPECT * h) // grid * grid)
    h = min(h, int(MAX_ASPECT * w) // grid * grid)
    return w, h


def reference_sizes(sizes, budget: int = MAX_REFERENCE_TOKENS):
    """Sizes on the 32 px grid for each (width, height) reference, together within the token budget.

    References that fit are kept at their own size (floored to the grid). When
    the set runs over the budget, every reference is scaled down by the same
    factor until it fits.
    """
    scale = 1.0
    while True:
        out = [fit_size(w, h, GRID, scale) for w, h in sizes]
        tokens = sum((w // GRID) * (h // GRID) for w, h in out)
        if tokens <= budget or scale < 0.05:
            return out
        scale *= min(0.99, math.sqrt(budget / tokens))


def prepare_references(images):
    """Crop to 6:1, then resize each [1, H, W, C] reference to its grid size within the budget."""
    images = [_crop_aspect(image[:1, ..., :3]) for image in images]
    sizes = reference_sizes([(int(i.shape[2]), int(i.shape[1])) for i in images])
    prepared = []
    for image, (w, h) in zip(images, sizes):
        if (int(image.shape[2]), int(image.shape[1])) != (w, h):
            image = _lanczos(image, w, h)
        prepared.append(image)
    return prepared


def edit_canvas(width: int, height: int):
    """The canvas an edit renders at: the first reference's size on the 32 px grid, within the output limits."""
    return fit_size(width, height, GRID)


class StimmaIdeogram46References:
    """Encode Ideogram 4.6 reference images and pick the canvas."""

    @classmethod
    def INPUT_TYPES(cls):
        optional = {f"image_{i}": ("IMAGE",) for i in range(1, MAX_REFERENCES + 1)}
        optional["references_only"] = ("BOOLEAN", {"default": False})
        return {
            "required": {
                "positive": ("CONDITIONING",),
                "vae": ("VAE",),
                "width": ("INT", {"default": 1024, "min": MIN_SIDE, "max": MAX_SIDE, "step": CANVAS_GRID}),
                "height": ("INT", {"default": 1024, "min": MIN_SIDE, "max": MAX_SIDE, "step": CANVAS_GRID}),
                "edit_at_resolution": ("BOOLEAN", {"default": False}),
            },
            "optional": optional,
        }

    RETURN_TYPES = ("CONDITIONING", "LATENT", "INT", "INT")
    RETURN_NAMES = ("positive", "latent", "width", "height")
    FUNCTION = "execute"
    CATEGORY = "Stimma/Utils"
    DESCRIPTION = (
        "Ideogram 4.6 reference preparation. Without images the canvas is width x height. With "
        "images, each is resized to the 32 px token grid within the 20,480-token reference budget "
        "and encoded as a reference; the canvas is the first image's size, or width x height when "
        "edit_at_resolution or references_only is on."
    )

    def execute(self, positive, vae, width, height, edit_at_resolution=False, references_only=False, **images):
        import node_helpers

        refs = [images[f"image_{i}"] for i in range(1, MAX_REFERENCES + 1) if images.get(f"image_{i}") is not None]
        refs = [frame[None] for batch in refs for frame in batch][:MAX_REFERENCES]
        if refs:
            latents = [vae.encode(image) for image in prepare_references(refs)]
            positive = node_helpers.conditioning_set_values(positive, {"reference_latents": latents}, append=True)
        if refs and not (edit_at_resolution or references_only):
            width, height = edit_canvas(int(refs[0].shape[2]), int(refs[0].shape[1]))
        else:
            width, height = fit_size(width, height, CANVAS_GRID)
        import comfy.model_management

        latent = torch.zeros([1, 128, height // 16, width // 16], device=comfy.model_management.intermediate_device())
        return (positive, {"samples": latent}, width, height)


def snap_back(image: torch.Tensor, reference: torch.Tensor, change_threshold: float, blur: float,
              feather: float, shade_match: bool, enabled: bool = True,
              edit_at_resolution: bool = False) -> torch.Tensor:
    """Resize an edit rendered on the reference's 32 px grid back to the reference size, then
    restore the pixels it did not change (Ideogram's snapback). Other sizes, and edits
    rendered at a requested resolution, pass through."""
    h, w = int(reference.shape[1]), int(reference.shape[2])
    if edit_at_resolution or max(w, h) > MAX_ASPECT * min(w, h):
        # Reframes, and references center-cropped to 6:1, no longer line up with the original pixels.
        return image
    grid_size = edit_canvas(w, h)
    if (int(image.shape[2]), int(image.shape[1])) == grid_size != (w, h):
        image = F.interpolate(image.movedim(-1, 1), size=(h, w), mode="bicubic").movedim(1, -1).clamp(0.0, 1.0)
    if not enabled or image.shape[1:3] != reference.shape[1:3]:
        return image
    from comfy_extras.nodes_ideogram4 import snapback

    # The blur kernel reflect-pads about 4 sigma, which must stay inside the image.
    blur = min(blur, max(0.0, (min(h, w) - 2) / 4.0 - 0.5))

    ref = reference[0, ..., :3].to(image)
    return torch.stack([snapback(frame[..., :3], ref, None, change_threshold, blur, feather, shade_match)
                        for frame in image])


class StimmaIdeogram46Snapback:
    """Return an Ideogram 4.6 edit at the edited image's size with untouched pixels restored."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "enabled": ("BOOLEAN", {"default": True}),
                "change_threshold": ("FLOAT", {"default": 15.0, "min": 0.0, "max": 255.0, "step": 0.5}),
                "blur": ("FLOAT", {"default": 8.0, "min": 0.0, "max": 64.0, "step": 0.5}),
                "feather": ("FLOAT", {"default": 60.0, "min": 0.0, "max": 512.0, "step": 1.0}),
                "shade_match": ("BOOLEAN", {"default": True}),
                "edit_at_resolution": ("BOOLEAN", {"default": False}),
            },
            "optional": {"reference": ("IMAGE",), "references_only": ("BOOLEAN", {"default": False})},
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "execute"
    CATEGORY = "Stimma/Utils"
    DESCRIPTION = (
        "Ideogram 4.6 edit snapback. An edit rendered at the edited image's grid size is resized back "
        "to that image's size and, when enabled, the pixels it did not change are copied back so they "
        "don't drift over repeated edits. Generations, and edits rendered at a requested resolution "
        "(edit_at_resolution), pass through."
    )

    def execute(self, image, enabled=True, change_threshold=15.0, blur=8.0, feather=60.0, shade_match=True,
                edit_at_resolution=False, reference=None, references_only=False):
        if references_only or reference is None:
            return (image,)
        return (snap_back(image, reference, change_threshold, blur, feather, shade_match, enabled,
                          edit_at_resolution),)
