# EmpireTitan Nodes

Custom ComfyUI nodes for **Empire: Titans & Dragons** (Stillfront/Goodgame) AI art & animation pipelines.

Currently ships with a color-matching toolkit for correcting hue/tone drift in generated game sprites.

---

## Install

Copy the folder into your ComfyUI install:

```
ComfyUI/custom_nodes/comfyui-EmpireTitan-Nodes/
```

Restart ComfyUI. Nodes appear under the `EmpireTitans/color` category.

Requires: `numpy`, `torch`, `opencv-python` (all bundled with ComfyUI).

---

## Nodes

### `Color Match (EMTD)`

Corrects color drift in generated images by learning a transform from a reference pair (drifted → clean) and applying it to new images. Two modes via the `use_preset` toggle:

**Build mode** — Learn a new correction:
- `source_ref` — drifted reference image (e.g. your AI output)
- `target_ref` — clean reference image (same subject, correct colors)
- `method`:
  - `reinhard` — LAB mean+std transfer. Low-parameter, safe across different palettes. **Default — use this for cross-character correction.**
  - `hist` — LAB per-channel histogram matching. Stronger match but can clip highlights when applied to a different palette than the reference pair. Best for same-character correction.
- `save_as` — if non-empty, persists the learned model to `presets/<name>.json`

**Preset mode** — Reuse a saved correction:
- `preset_name` — dropdown of saved presets, populated live from disk

**Shared inputs:**
- `image` — the image or batch to correct
- `image_mask` — foreground mask (Comfy convention: `1 = background`, `0 = foreground`). Used to restrict the correction to non-transparent pixels.
- `strength` — 0..1 blend between original and fully-matched output
- Optional `source_mask` / `target_mask` for masking the reference pair in build mode

**Outputs:** `(IMAGE, MASK, STRING preset_path)` — the corrected image, pass-through mask, and the saved preset path (if any).

**Live preview:** After running the workflow once, the node caches the inputs server-side and shows a 384px preview that updates within ~180 ms when you drag `strength`, flip `method`, or swap presets — no need to re-queue the workflow.

---

### `Color Match Combine Presets (EMTD)`

Merges multiple saved presets into a single averaged preset. Useful for building a "universal" correction from several character-specific pairs — each pair's palette quirks average out, leaving the shared AI-pipeline drift.

- `preset_N` dropdowns — start with 2 slots; click `+ preset slot` / `- preset slot` to add or remove (2–10 slots)
- `save_as` — name for the new combined preset
- Method is auto-detected; mixing `reinhard` and `hist` presets raises an error

**Combine math:**
- Reinhard: equal-weight average of the 4 stat vectors (`src_mean`, `src_std`, `tgt_mean`, `tgt_std`) — each preset contributes equally regardless of original image size.
- Hist: pointwise mean of the 3 channel LUTs, clipped back to `uint8`.

Note: this averages the **parameters** of the transforms, not the outputs of running each transform separately and averaging those. The two are not equivalent (especially for the reinhard `tgt_std / src_std` ratio). Stat-averaging is a cheap first-order approximation that works well in practice for building a "universal" correction from several similar drift patterns — but if you want true ensembling, run each preset and blend the resulting images with an external node.

---

## Presets

Stored as small, human-readable JSON files in [`presets/`](./presets/):

- Reinhard: ~20 lines, 12 floats total (3 means + 3 stds for src and tgt)
- Hist: ~800 bytes (three 256-entry LUTs)

Safe to edit by hand, commit to git, copy between machines.

---

## Typical workflows

**Correct a single character:**
```
LoadImage (drifted)  ─┐
LoadImage (clean)    ─┼─>  Color Match (EMTD, build, save_as=moneybags_v1)  ─>  output
LoadImage (new frame)─┘
```

**Reuse a preset on later runs:**
```
LoadImage (new frame) ─>  Color Match (EMTD, preset=moneybags_v1)  ─>  output
```

**Build a universal preset from multiple pairs:**
1. Build per-character presets (`moneybags_v1`, `diana_v1`, `spy_v1`, ...) with the main node.
2. Drop in `Color Match Combine Presets`, pick them, `save_as=emtd_universal`.
3. Use `emtd_universal` in the main node for every character.

---

## Notes

- **Comfy mask convention:** Internally the node treats `1 = background`, `0 = foreground`. This matches `LoadImage`'s `MASK` output (alpha channel, where transparent=1), so you can wire that in raw. **Masks from most segmentation nodes (SAM, Segment Anything, BiRefNet, etc.) use the opposite convention** (`1 = foreground`); insert an `InvertMask` node before wiring them in, or the correction will be applied to the wrong pixels.
- **Live preview needs a seed run:** The first workflow execution caches inputs so the preview endpoint has something to compute on. Subsequent tweaks are live.
- **Preset list is live:** Saving a preset in one node updates the dropdowns in every other color-match node without restarting ComfyUI.
- **Histogram matching vs. Reinhard:** Hist is more aggressive and exactly matches the reference pair's distribution — great for same-character drift correction. Reinhard is low-parameter and generalizes across palettes — use it for universal/combined presets.

---

## File layout

```
EmpireTitanNodes/
├── __init__.py              node registration
├── color_match.py           Python node logic + HTTP endpoints
├── web/
│   └── color_match.js       frontend: widget show/hide, live preview, preset refresh
└── presets/                 saved preset JSONs
```
