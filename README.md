# EmpireTitan Nodes

Custom ComfyUI nodes for **Empire: Titans & Dragons** (Stillfront/Goodgame) AI art & animation pipelines.

Currently ships with:
- a **color-matching toolkit** for correcting hue/tone drift in generated game sprites
- a **chroma-clean** matte refiner that punches out backdrop leaks and despills edge halos downstream of BiRefNet / RMBG 2.0
- a **tiled background-removal** wrapper around BiRefNet / RMBG 2.0 that recovers edge detail lost to the models' internal downsample

---

## Install

Copy the folder into your ComfyUI install:

```
ComfyUI/custom_nodes/comfyui-EmpireTitan-Nodes/
```

Restart ComfyUI. Nodes appear under `EmpireTitans/color` (Color Match + Combine) and `EmpireTitans/matte` (Chroma Clean, Tiled Background Removal).

The **Tiled Background Removal** node depends on the [`comfyui-rmbg`](https://github.com/1038lab/ComfyUI-RMBG) pack being installed in the same `custom_nodes` directory — it reuses that pack's model loaders and post-processing helpers. The other nodes in this pack work without it.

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

### `Chroma Clean (EMTD)`

Refines a matte from BiRefNet / RMBG 2.0 / similar against a known-color backdrop. Fixes the two classic failure modes left over from pure-segmentation keying:

- **Chroma punch-out** — pixels inside the matte that are actually the backdrop color get removed. Handles "segmentation net filled in a cavity" cases (e.g. green leaking through a small hole between hair strands).
- **Despill** — where the dominant backdrop channel exceeds the other two, it's pulled down to that ceiling. Removes the color tint on edge halos where the backdrop bled into the subject.

**Inputs:**
- `image` — RGB from the generator, still on the backdrop
- `alpha_mask` — primary matte from BiRefNet / RMBG (or any `1=foreground` mask)
- `bg_color` — hex of the backdrop (default `#00FE00` green; also works with bluescreen, red, etc.)
- `chroma_threshold` — LAB distance below which a pixel is treated as backdrop (default 28; raise for noisier backdrops)
- `chroma_feather` — width of the soft ramp above the threshold (default 12)
- `despill_strength` — 0..1, how aggressively to clamp the dominant bg channel. Keep low on characters whose palette overlaps the backdrop hue (green characters on greenscreen, etc.)
- `invert_input_mask` — OFF for BiRefNet/RMBG, ON for LoadImage alpha
- `invert_output_mask` — ON if you want to feed the result straight into `Color Match (EMTD)` (which uses the `1=background` convention)

**Outputs:** `(IMAGE, MASK, MASK)` — despilled RGB, refined alpha, and the raw chroma-detection mask for debugging / threshold tuning.

---

### `Tiled Background Removal (EMTD)`

Wrapper around BiRefNet / RMBG 2.0 that splits the input into a grid of overlapping tiles, runs inference on each tile at its native resolution, and reassembles a full-resolution mask with feathered seams. Recovers fine-edge detail (hair strands, crown tips, cavity outlines) that a single model pass loses to its internal 1024² downsample.

Produces **the same output shape** as the reference nodes (`IMAGE`, `MASK`, `MASK_IMAGE`), so you can drop it in as a direct replacement wherever `Remove Background (RMBG)` or `BiRefNet (RMBG)` currently sit.

**Inputs:**
- `image` — input image batch
- `model` — dropdown of RMBG-2.0 + every BiRefNet variant from `comfyui-rmbg`'s `MODEL_CONFIG` (general, portrait, matting, HR, 512x512, lite, etc.)
- `tile_size` — pixels per tile (default 1024; match a model's native res for best quality)
- `tile_overlap` — pixels shared between neighbouring tiles (default 128; higher = smoother seams and more compute)
- `use_global_context` — when on, also runs the model once on the full image to anchor semantics; tiles alone can mis-segment when they don't contain recognisable subject structure
- `global_weight` — 0..1, weight of that coarse full-image mask when blended with the tiled detail mask (default 0.35)
- `sensitivity` — RMBG-2.0 only; lower = more aggressive mask
- `process_res` — internal inference resolution per tile. 0 = auto (tile_size for RMBG, per-model default for BiRefNet)
- `mask_blur`, `mask_offset`, `invert_output`, `refine_foreground`, `background`, `background_color` — identical to the reference nodes
- `safezone_mask` (optional MASK) — regions painted `1` in this mask are force-kept as foreground. Use for small features the matte net drops out (eyes, earrings, thin props). Applied after blur/offset so the guarantee survives erosion, before invert so it follows the invert toggle. Same `1=foreground` convention as the node's output.

**Outputs:** `(IMAGE, MASK, MASK_IMAGE)` — composite (RGBA or color-backed per `background`), mask alone, mask as a 3-channel image for preview nodes.

**Cost:** one model inference per tile, plus one more for the global pass when enabled. A 2048² image with tile_size=1024 / overlap=128 runs ≈9 tile inferences + 1 global = 10× a single-pass call. Trade time for matte quality.

#### Safezone mask — protecting regions the model drops

The matte net sometimes mis-classifies small high-contrast features (eyes, teeth, earrings, thin prop edges) as background. Wire a `safezone_mask` into the node to force those pixels to stay foreground no matter what the model said.

**Where it applies in the pipeline:**

```
model mask (tiled + optional global)
  ├─ sensitivity      (RMBG only)
  ├─ mask_blur
  ├─ mask_offset      (erode / dilate)
  ├─ safezone union   ← painted regions become 1 here
  └─ invert_output
```

Applying the union *after* blur/offset means a negative `mask_offset` (erode) still can't carve into a protected pixel. Applying it *before* `invert_output` means flipping the invert toggle flips the safezone alongside the rest — semantics stay consistent.

**How to produce the mask** — pick whatever fits your workflow:

- **`MaskEditor`** — paint a quick blob over the eye (or whatever) per frame. Fastest for one-offs.
- **SAM / Segment Anything** — click-seed the eye region, get a clean auto-mask. Scales to batches where eye positions shift frame-to-frame.
- **Face-landmark node** (e.g. Impact Pack's FaceDetailer → mask) — auto-produce eye/mouth masks for character portraits.
- **Static composite mask** — hand-painted once, reused across a whole walk cycle when the subject stays centred.

**Batch behaviour:** feed a per-frame mask batch for moving features, or a single mask for static ones — the node broadcasts a `B=1` mask across the whole image batch, and falls back to the last mask if batch lengths don't match.

**Compatibility:** the input is optional; existing workflows that don't wire it behave exactly as before.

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

**Clean a greenscreen sprite (biref + chroma refinement):**
```
LoadImage ─> BiRefNet / RMBG ─┐
                              ├─> Chroma Clean (EMTD, bg_color=#00FE00)
LoadImage (same) ─────────────┘
```
The `mask` output is the refined alpha; the `image` output is the despilled RGB.
For characters with green in their palette (Dragonwitch, Spy), drop `despill_strength` to ~0.3 or raise `chroma_threshold` so the character's greens survive.

**High-quality pipeline — tiled matte + chroma refinement:**
```
LoadImage ─> Tiled Background Removal (EMTD, model=BiRefNet-general, tile_size=1024, overlap=128)
                │  IMAGE
                └> Chroma Clean (EMTD, bg_color=#00FE00)
```
Use when the source is >1024² or when the silhouette has fine detail that the single-pass nodes miss. `Tiled Background Removal` replaces the `BiRefNet / RMBG` node in the greenscreen pipeline above without any other wiring changes.

**Protecting the eyes (or any feature the matte net keeps dropping):**
```
LoadImage ──┬─> Tiled Background Removal (EMTD) ─> Chroma Clean (EMTD)
            │         ▲
MaskEditor ─┴── safezone_mask
```
Paint a blob over the eye area in `MaskEditor` (or generate one from SAM / a face-landmark node). Wire into the node's `safezone_mask` input. Those pixels are guaranteed foreground regardless of the model's decision — useful when BiRefNet carves the eye whites out as "hole in the character".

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
├── color_match.py           Color Match + Combine Presets (Python + HTTP endpoints)
├── chroma_clean.py          Chroma Clean matte-refinement node
├── tiled_rmbg.py            Tiled BiRefNet / RMBG 2.0 wrapper
├── pyproject.toml           ComfyUI Manager metadata
├── web/
│   └── color_match.js       frontend: widget show/hide, live preview, preset refresh
├── presets/                 saved color-match preset JSONs
└── workflow/                example workflow snapshots
```
