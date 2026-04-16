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

- **Comfy mask convention:** Masks are inverted internally (`1 = background`). Wire them in raw from `LoadImage`'s `MASK` output — no need to invert before the node.
- **Live preview needs a seed run:** The first workflow execution caches inputs so the preview endpoint has something to compute on. Subsequent tweaks are live.
- **Preset list is live:** Saving a preset in one node updates the dropdowns in every other color-match node without restarting ComfyUI.
- **Histogram matching vs. Reinhard:** Hist is more aggressive and exactly matches the reference pair's distribution — great for same-character drift correction. Reinhard is low-parameter and generalizes across palettes — use it for universal/combined presets.

---

## CLI scripts

Two standalone Python scripts in [`scripts/`](./scripts/) share the preset format with the node and can be used outside ComfyUI:

```bash
# Build and save a preset, optionally apply in one shot
python scripts/color_match_cli.py build \
    --source drifted.png --target clean.png \
    --method reinhard --save moneybags \
    --apply sheet.png --out sheet_matched.png

# Apply a saved preset to a folder of frames
python scripts/color_match_cli.py apply \
    --preset moneybags --apply-dir ./frames --out-dir ./frames_matched --strength 0.8

# List all saved presets
python scripts/color_match_cli.py list

# Combine multiple presets into one
python scripts/combine_presets.py --presets moneybags diana spy --save universal
python scripts/combine_presets.py --all --save pooled_all
```

Only requires `numpy` and `opencv-python`. Respects the alpha channel of PNG inputs for masking (threshold configurable via `--alpha-thresh`). Handles 8-bit and 16-bit PNG inputs — math runs in float precision so 16-bit inputs aren't banded by an 8-bit round-trip, and output bit depth matches the input.

**Preset folders are separate** so CLI-built presets don't clutter the ComfyUI dropdowns: node presets live in [`presets/`](./presets/), CLI presets in [`scripts/presets/`](./scripts/presets/). Copy a JSON between the two folders if you want to use it in the other tool.

---

## File layout

```
EmpireTitanNodes/
├── __init__.py              node registration
├── color_match.py           Python node logic + HTTP endpoints
├── web/
│   └── color_match.js       frontend: widget show/hide, live preview, preset refresh
├── scripts/
│   ├── color_match_cli.py   standalone CLI (build / apply / list)
│   ├── combine_presets.py   standalone preset merger
│   └── presets/             CLI preset JSONs (isolated from the node)
└── presets/                 ComfyUI node preset JSONs
```
