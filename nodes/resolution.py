"""Output sizes for models with a total pixel limit."""

import math


class StimmaLimitResolution:
    """Bring a size under a pixel limit, keeping its shape."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "width": ("INT", {"default": 1024, "min": 64, "max": 16384}),
                "height": ("INT", {"default": 1024, "min": 64, "max": 16384}),
                "max_pixels": ("INT", {"default": 2097152, "min": 65536, "max": 268435456}),
                "step": ("INT", {"default": 16, "min": 1, "max": 512}),
            },
        }

    RETURN_TYPES = ("INT", "INT")
    RETURN_NAMES = ("width", "height")
    FUNCTION = "execute"
    CATEGORY = "Stimma/Utils"
    DESCRIPTION = (
        "Pass a size through, scaled down when it has more pixels than the model "
        "handles well. The shape is kept to within one step."
    )

    def execute(self, width, height, max_pixels, step):
        if width * height <= max_pixels:
            return (width, height)
        scale = math.sqrt(max_pixels / (width * height))
        width = max(step, round(width * scale / step) * step)
        # Rounding the width up must not push the area back over the limit.
        height = max(step, min(round(height * scale / step), max_pixels // width // step) * step)
        return (width, height)
