from .color_match import ColorMatchNode, ColorMatchCombinePresets

NODE_CLASS_MAPPINGS = {
    "EMTD_ColorMatch": ColorMatchNode,
    "EMTD_ColorMatchCombine": ColorMatchCombinePresets,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "EMTD_ColorMatch": "Color Match (EMTD)",
    "EMTD_ColorMatchCombine": "Color Match Combine Presets (EMTD)",
}

WEB_DIRECTORY = "./web"

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
