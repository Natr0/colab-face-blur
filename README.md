# colab-face-blur

**Blur, pixelate or black out every face in your photos and videos before you share them.** Runs in Google Colab on a Tesla T4 — or on CPU for still images.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mohamedELamin12/colab-face-blur/blob/main/notebooks/face_blur_t4.ipynb)
[![CI](https://github.com/mohamedELamin12/colab-face-blur/actions/workflows/ci.yml/badge.svg)](https://github.com/mohamedELamin12/colab-face-blur/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/python-3.11-3776AB?logo=python&logoColor=white)](requirements.txt)

| Step | Tool |
| --- | --- |
| Face detection (all faces per frame) | MTCNN from `facenet-pytorch` (`keep_all=True`) |
| Blur / pixelate / blackout with a feathered elliptical or rectangular mask | `blurkit.py` (pure NumPy, unit-tested, embedded in the notebook) |
| Video reading and writing | OpenCV (`opencv-python-headless`) |

---

## Table of contents

- [Visual tour](#visual-tour)
- [Good-faith use](#good-faith-use)
- [What you get](#what-you-get)
- [Open in Colab](#open-in-colab)
- [Notebook walkthrough](#notebook-walkthrough)
- [Settings](#settings)
- [How it works](#how-it-works)
  - [Detection](#detection)
  - [Box expansion](#box-expansion)
  - [Obscuring: blur, pixelate, black](#obscuring-blur-pixelate-black)
  - [Feathered masks](#feathered-masks)
  - [The `blurkit.py` helpers](#the-blurkitpy-helpers)
  - [Video processing](#video-processing)
- [Outputs](#outputs)
- [Tuning, troubleshooting and limits](#tuning-troubleshooting-and-limits)
- [Local tests and development](#local-tests-and-development)
- [Regenerating the README visuals](#regenerating-the-readme-visuals)
- [Repository layout](#repository-layout)
- [License](#license)

---

## Visual tour

### How it works

![Pipeline: photo or video → MTCNN detects faces → expand boxes → obscure (blur/pixelate/black) → feathered mask → blurred PNG or MP4](docs/architecture.svg)

### Original → detected → obscured (real MTCNN run)

![Left: original photo of two people. Middle: the same photo with red face boxes. Right: both faces blurred with a feathered ellipse](docs/demo-blur.png)

The Ultralytics `zidane.jpg` sample run through the same MTCNN detector settings as the notebook (`keep_all=True`, `min_face_size=20`, `thresholds=[0.6, 0.7, 0.7]`, `factor=0.709`) and `blurkit.blur_faces(..., mode="blur", margin=0.35, strength=0.06, feather=0.25, shape="ellipse")`. Two faces were detected. MTCNN also returns two lower-confidence boxes (0.76 and 0.78) that fall below the notebook's `MIN_PROB = 0.85` and are ignored — all the `MIN_PROB` values in the notebook are applied on purpose.

### Three obscuring modes

![Three panels on the bus photo: MODE = blur, MODE = pixelate and MODE = black, with both faces obscured in each panel](docs/demo-modes.png)

`MODE = "pixelate"` uses the automatic block size (1/10 of the shorter box side); `MODE = "black"` zeroes the pixels inside the feathered mask.

### What the feathered masks look like

![Three grayscale masks: a soft-edged ellipse (feather 0.25), a hard-edged ellipse (feather 0) and a soft-edged rectangle](docs/demo-mask.png)

`feather_mask(height, width, feather, shape)` from `blurkit.py`: 1 in the core, smoothstep fade to 0 over the outer `FEATHER` fraction of the radius. `FEATHER = 0` gives a hard mask; `SHAPE = "rect"` covers the full expanded box — the strictest option.

> All four images are **real local runs** of MTCNN + `blurkit.py` on CPU, produced by [`tools/make_demo.py`](tools/make_demo.py). The notebook does exactly the same on the images and videos you upload.

---

## Good-faith use

This project is for **protecting people's privacy** before publishing photos or videos: bystanders, minors, customers, students, patients.

- Automated blur is a strong deterrent, **not** a guarantee of anonymity. Review every result before sharing.
- Check what the detector does **not** cover: reflections in windows or glasses, screens, documents, badges, name tags, tattoos, voice (the video output is silent on purpose).
- Use it only on media you have the right to process, and do not use it to hide identities while doing something harmful.

---

## What you get

- **A self-contained Colab notebook** (`notebooks/face_blur_t4.ipynb`) — `blurkit.py` is embedded, so the Colab link is all you need.
- **Every face in every photo**, not just the largest one (`keep_all=True`).
- **Three obscuring modes**: `"blur"` (Gaussian-like), `"pixelate"` (mosaic) or `"black"`.
- **Feathered masks** (ellipse or rectangle) so there is no visible hard rectangle around the blurred face, with `MARGIN` expansion to cover hair, ears and chin.
- **`blurred_<name>.png`** for each uploaded photo, with a before/after preview grid.
- **`blurred_<name>.mp4`** for an uploaded video: silent (audio is dropped on purpose), frame by frame, same settings.
- **Pure-NumPy helpers** that are unit-tested locally without torch or a GPU.

---

## Open in Colab

1. Click the badge above, or open:

   ```text
   https://colab.research.google.com/github/mohamedELamin12/colab-face-blur/blob/main/notebooks/face_blur_t4.ipynb
   ```

2. In Colab choose **Runtime → Change runtime type → T4 GPU** (recommended for video; still images also work on CPU).
3. Run the cells from top to bottom. The notebook installs `facenet-pytorch` and `opencv-python-headless`, builds the MTCNN detector, and then asks you to **upload one or more photos and optionally a short video**.
4. Adjust `MODE`, `MARGIN`, `STRENGTH`, `FEATHER`, `SHAPE`, `PIXEL_BLOCK` or `MIN_PROB` in the **Settings** cell and re-run the cells below.
5. For videos, start with a short clip: MTCNN runs once per frame.

---

## Notebook walkthrough

| # | Section | What it does |
| --- | --- | --- |
| 1 | Title and overview | What the notebook produces, tools and license notes. |
| 2 | Check the GPU + install | Prints the device, then `%pip install -q -U facenet-pytorch opencv-python-headless`. |
| 3 | Imports | torch, `facenet_pytorch.MTCNN`, OpenCV, numpy, PIL, matplotlib. Includes a compatibility shim so `facenet-pytorch`'s legacy checkpoints load under PyTorch 2.6+. |
| 4 | **Face detector** | `mtcnn = MTCNN(keep_all=True, min_face_size=20, thresholds=[0.6, 0.7, 0.7], factor=0.709, device=device)`. |
| 5 | **Settings** | `MODE`, `MARGIN`, `STRENGTH`, `FEATHER`, `SHAPE`, `PIXEL_BLOCK`, `MIN_PROB` (see the table below). |
| 6 | **Helper functions** | The full `blurkit.py` module embedded verbatim. |
| 7 | **Upload files** | `files.upload()`; collects the uploaded paths and splits them into `image_paths` and `video_paths` by extension (`.jpg .jpeg .png .bmp .webp` / `.mp4 .mov .avi .mkv`). |
| 8 | **Preview one photo** | Defines `detect_faces()` (applies `MIN_PROB`, handles MTCNN's object-dtype boxes), `draw_boxes()` and `obscure()`; shows original / detected boxes / obscured for the first photo. |
| 9 | **Process all uploaded photos** | Every image → `blurred_<stem>.png`; prints the face count per image and shows up to four before/after pairs. |
| 10 | **Process a video (optional)** | Reads the first uploaded video frame by frame with OpenCV, detects and obscures each frame, writes a silent `blurred_<stem>.mp4`, prints progress every 50 frames. |
| 11 | **Save to Google Drive (optional)** | Commented cell that copies the blurred PNGs/MP4 to `MyDrive/`. |
| 12 | **Tuning, troubleshooting and limits** | How to raise `MARGIN`, change `STRENGTH` or `FEATHER`, switch to `SHAPE = "rect"`, speed notes and limits. |

---

## Settings

| Setting | Default | Meaning |
| --- | --- | --- |
| `MODE` | `"blur"` | `"blur"` (Gaussian-like), `"pixelate"` (mosaic) or `"black"`. |
| `MARGIN` | `0.35` | Expand each face box by this fraction of its width/height before masking. Raise to `0.5–0.6` if hair, ears or chin still show. |
| `STRENGTH` | `0.06` | Blur radius as a fraction of the shorter box side. `0.06` is strong; `0.1` is extreme. |
| `FEATHER` | `0.25` | Soft edge of the mask as a fraction of its radius (`0` = hard edge). |
| `SHAPE` | `"ellipse"` | Elliptical mask looks natural for faces; `"rect"` obscures the full expanded box (strictest). |
| `PIXEL_BLOCK` | `None` | Pixelation block size in pixels; `None` = automatic, 1/10 of the shorter box side (at least 2). |
| `MIN_PROB` | `0.85` | Ignore detections below this confidence. Lower it if a real face is missed; raise it to ignore reflections and posters. |

---

## How it works

### Detection

MTCNN scans the image and returns `(boxes, probs)`: `boxes` is `(N, 4)` in `[x1, y1, x2, y2]` pixels, `probs` is the confidence per face. `keep_all=True` keeps every face, not just the largest. `min_face_size=20` ignores faces smaller than about 20 px. The notebook's `detect_faces()` drops detections below `MIN_PROB` and converts MTCNN's object-dtype arrays to floats.

### Box expansion

`expand_box(box, margin, width, height)`:

```text
box_w = x2 − x1,  box_h = y2 − y1
x1 −= box_w × margin,  x2 += box_w × margin
y1 −= box_h × margin,  y2 += box_h × margin
```

and clamps to the image. With `MARGIN = 0.35` the box grows by 70 % in width and height, covering hair, ears and chin.

### Obscuring: blur, pixelate, black

Only the **expanded box's crop** is modified, so pixels outside the face box can never bleed into the result:

| `MODE` | What happens to the crop |
| --- | --- |
| `"blur"` | `gaussian_blur(region, radius)` — three passes of a box blur with box radius `max(1, round(radius / √3))`, computed with cumulative sums; `radius = max(2, round(shorter_side × STRENGTH))`. |
| `"pixelate"` | `pixelate(region, block)` — averages cells of `block × block` pixels (default `max(2, round(shorter_side / 10))`) and repeats the value. |
| `"black"` | The crop becomes zeros (black). |

### Feathered masks

`feather_mask(height, width, feather, shape)` builds a float mask in `[0, 1]`:

- **`"ellipse"`**: normalised radius `r = sqrt(u² + v²)` from the crop centre.
- **`"rect"`**: `r = max(|u|, |v|)` so it fills the whole crop.
- The mask is **1** where `r ≤ 1 − feather`, and fades to **0** at `r = 1` with smoothstep `t²(3 − 2t)`.
- `feather = 0` gives a hard 0/1 mask.

The obscured crop is blended into the original through this mask: `out = region × (1 − mask) + obscured × mask`, rounded back to `uint8`. That is why the blurred area has a soft natural edge instead of a visible rectangle.

### The `blurkit.py` helpers

| Function | Purpose |
| --- | --- |
| `expand_box(box, margin, width, height)` | Expand `(x1, y1, x2, y2)` by a fraction of its size, optionally clamped. |
| `box_blur(image, radius)` | One `(2r+1)×(2r+1)` box blur using cumulative sums (O(1) per pixel regardless of radius). |
| `gaussian_blur(image, radius, passes=3)` | Three box-blur passes with box radius `r / √3` — approximates a Gaussian with standard deviation about `radius`. |
| `pixelate(image, block=8)` | Mosaic: average each `block × block` cell and repeat it. |
| `feather_mask(height, width, feather=0.2, shape="ellipse")` | Soft ellipse or rectangle mask in `[0, 1]`. |
| `blur_faces(image, boxes, mode="blur", margin=0.3, strength=0.05, feather=0.2, min_blur=2, pixel_block=None, shape="ellipse")` | Full pipeline for one image: expand, obscure, mask-blend every box; returns a new `uint8` RGB image. |

All helpers are pure NumPy, validate their inputs and raise clear `ValueError`s for bad shapes, modes or parameters.

### Video processing

For a video, OpenCV reads frame → BGR, the notebook converts to RGB, calls `detect_faces` and `obscure`, converts back and writes with the `mp4v` codec at the source FPS and size. **Audio is dropped on purpose**: a silent clip removes voice identification too. MTCNN runs once per frame, so on a T4 expect roughly 10–25 fps of processing depending on resolution; a 30-second 30 fps clip can take a few minutes. Progress is printed every 50 frames.

---

## Outputs

```text
blurred_<name>.png      one blurred copy per uploaded photo
blurred_<name>.mp4      silent blurred copy of the first uploaded video (if any)
```

- Photos keep their original resolution; the saved PNG has the same pixel size as the input.
- The video keeps the source resolution and FPS, without an audio track.
- Up to four before/after pairs are shown inline in the notebook.
- **Drive (optional):** uncomment the last cell to copy the outputs to `MyDrive/`.

---

## Tuning, troubleshooting and limits

**Tuning**

- **Hair, ears, chin still visible:** raise `MARGIN` to `0.5–0.6`.
- **Blur looks weak:** raise `STRENGTH` to `0.08–0.1`, or use `MODE = "pixelate"` or `"black"`.
- **Too much blur outside the face:** lower `MARGIN` or `STRENGTH`, or lower `FEATHER`.
- **Strictest output:** `SHAPE = "rect"` with a slightly larger `MARGIN` covers the whole expanded box.
- **Missing small faces:** lower `MIN_PROB` (e.g. `0.7`) and/or reduce `min_face_size` in the `MTCNN(...)` call.
- **False positives** (posters, reflections, pictures on walls): raise `MIN_PROB` or remove boxes manually.

**Troubleshooting**

| Symptom | Fix |
| --- | --- |
| `ModuleNotFoundError: facenet_pytorch` or `cv2` | Run the `%pip install` cell again, then Runtime → Restart session, then run from the top. |
| `UnpicklingError … weights_only=True` | The notebook already patches `torch.load` for facenet-pytorch's legacy checkpoints; if you copied the cells elsewhere, keep that shim. |
| Video is very slow | Test with a shorter clip, or downscale the video first. MTCNN runs on every frame. |
| `OpenCV: Unable to open video` | Check the file extension is in `VIDEO_EXTS` and that the codec is one OpenCV can read. |
| No image uploaded | Skip the `files.upload()` prompt accidentally; run the upload cell again. |

**Limits**

- **Not a guarantee of anonymity.** A strong blur is hard to reverse, but partial blur (weak `STRENGTH`), tiny faces, profile views or faces missed by the detector can still reveal identity. Review every output.
- **Detector misses:** extreme angles, heavy occlusion, very small faces, cartoons and statues can be missed or only partially boxed. Check the "Detected: N" panel.
- **Only the first video** in the upload batch is processed.
- **Audio is always dropped** from the output video.
- **Metadata is not stripped** from saved images beyond what PIL/OpenCV write — check EXIF yourself if that matters.
- **Other identifying details** (tattoos, name tags, screens, reflections, licence plates) are not detected.

---

## Local tests and development

The helpers only need NumPy, so they can be tested without torch or a GPU:

```bash
pip install numpy
python -m unittest discover -s tests -t . -v      # 24 tests
python tools/build_notebook.py --check            # notebook is in sync with blurkit.py
```

`tools/build_notebook.py` rebuilds `notebooks/face_blur_t4.ipynb` and embeds `blurkit.py` verbatim. After editing `blurkit.py`, run:

```bash
python tools/build_notebook.py
```

The detector and video cells (MTCNN, OpenCV) are written for Colab and are not executed by the local test suite or CI.

---

## Regenerating the README visuals

The images in the visual tour were produced locally on CPU with the real detector:

```bash
pip install numpy pillow matplotlib torch facenet-pytorch
python tools/make_demo.py
```

What it does:

1. Patches `torch.load` for facenet-pytorch's legacy checkpoints and loads `MTCNN(keep_all=True, min_face_size=20, thresholds=[0.6, 0.7, 0.7], factor=0.709, device="cpu")`.
2. Downloads the Ultralytics sample photos `zidane.jpg` and `bus.jpg` into a temporary folder.
3. Applies the same `MIN_PROB = 0.85` filter as the notebook and calls `blurkit.blur_faces()` with the notebook's default settings and all three modes.
4. Renders `docs/demo-blur.png`, `docs/demo-modes.png` and `docs/demo-mask.png` (`feather_mask` visualisation).

`docs/architecture.svg` is hand-written SVG. The demo photos are independent sample images that happen to include visible faces; no private data is used.

---

## Repository layout

```text
colab-face-blur/
  blurkit.py                     pure-NumPy helpers (box blur, Gaussian, pixelate, mask, blur_faces)
  notebooks/face_blur_t4.ipynb   the Colab notebook (self-contained, blurkit.py embedded)
  tools/build_notebook.py        rebuilds the notebook; `--check` verifies it is in sync
  tools/make_demo.py             regenerates docs/ with real MTCNN runs
  tests/test_blurkit.py          24 unit tests for the helpers
  docs/                          architecture.svg + demo-blur.png, demo-modes.png, demo-mask.png
  requirements.txt               Colab pip requirements and local test note
  .github/workflows/ci.yml       unittest + build_notebook.py --check on Python 3.11
```

---

## License

[MIT](LICENSE)
