"""Canvas and model selection for unified generation and editing workflows."""


class StimmaImageModeLatent:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"generation": ("LATENT",), "edit": ("LATENT",)},
            "optional": {"image": ("IMAGE",)},
        }

    RETURN_TYPES = ("LATENT",)
    RETURN_NAMES = ("latent",)
    FUNCTION = "execute"
    CATEGORY = "Stimma/Utils"
    DESCRIPTION = (
        "Use the generation canvas when no image is supplied, or the "
        "reference-aligned edit canvas when an image is supplied."
    )

    def execute(self, generation, edit, image=None):
        return (generation if image is None else edit,)


class StimmaImageModeModel:
    """Choose the model prepared for the images a request actually has."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "without_image": ("MODEL", {"lazy": True}),
                "with_image": ("MODEL", {"lazy": True}),
            },
            "optional": {"image": ("IMAGE",)},
        }

    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "execute"
    CATEGORY = "Stimma/Utils"
    DESCRIPTION = (
        "Use one model when the optional image is supplied and another when it "
        "is not. Only the model in use is prepared."
    )

    def check_lazy_status(self, without_image=None, with_image=None, image=None):
        name, model = ("without_image", without_image) if image is None else ("with_image", with_image)
        return [name] if model is None else []

    def execute(self, without_image=None, with_image=None, image=None):
        return (without_image if image is None else with_image,)
