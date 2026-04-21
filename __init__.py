from .color_match import ColorMatchNode, ColorMatchCombinePresets
from .chroma_clean import ChromaCleanNode

NODE_CLASS_MAPPINGS = {
    "EMTD_ColorMatch": ColorMatchNode,
    "EMTD_ColorMatchCombine": ColorMatchCombinePresets,
    "EMTD_ChromaClean": ChromaCleanNode,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "EMTD_ColorMatch": "Color Match (EMTD)",
    "EMTD_ColorMatchCombine": "Color Match Combine Presets (EMTD)",
    "EMTD_ChromaClean": "Chroma Clean (EMTD)",
}

# Tiled RMBG depends on the comfyui-rmbg pack. Register it only if that pack
# is installed — other nodes in this pack should still load regardless.
# Catch broadly: any failure to load this module must be visible in the log,
# not silently hidden behind the exception filter.
try:
    from .tiled_rmbg import TiledRMBGNode
    NODE_CLASS_MAPPINGS["EMTD_TiledRMBG"] = TiledRMBGNode
    NODE_DISPLAY_NAME_MAPPINGS["EMTD_TiledRMBG"] = "Tiled Background Removal (EMTD)"
    print("[EmpireTitans] Tiled Background Removal (EMTD) registered")
except Exception as _e:
    import traceback
    print(f"[EmpireTitans] Tiled Background Removal NOT registered: {type(_e).__name__}: {_e}")
    traceback.print_exc()

WEB_DIRECTORY = "./web"

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
