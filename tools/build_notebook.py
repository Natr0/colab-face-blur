#!/usr/bin/env python3
"""Build notebooks/face_blur_t4.ipynb from the cells below.

The helper module blurkit.py is embedded verbatim in the notebook so the
notebook works standalone in Colab. Run this script after editing blurkit.py
or any cell:

    python tools/build_notebook.py          # write the notebook
    python tools/build_notebook.py --check  # exit 1 if the notebook is stale
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "face_blur_t4.ipynb"
HELPERS = ROOT / "blurkit.py"


def md(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": text.strip("\n").splitlines(keepends=True),
    }


def code(text: str) -> dict:
    lines = text.strip("\n").splitlines(keepends=True)
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": lines,
    }


def build_cells() -> list[dict]:
    helpers = HELPERS.read_text(encoding="utf-8").rstrip() + "\n"

    return [
        md(
            """
# Face Blur / Privacy Tool for Photos and Videos (Google Colab, T4)

Detect every face in your photos and videos with **MTCNN** and obscure them
with a feathered elliptical **blur**, **pixelation** or **black box** before
you share them.

| Step | Tool |
| --- | --- |
| Face detection (multiple faces per frame) | MTCNN from `facenet-pytorch` |
| Blur / pixelate / blackout with soft elliptical mask | `blurkit.py` (embedded, pure NumPy) |
| Video I/O | OpenCV (`opencv-python-headless`) |

**Runtime:** `Runtime -> Change runtime type -> T4 GPU`. It also works on CPU,
just slower for video.

**Good-faith use:** this is for protecting people's privacy (blurring
bystanders, faces of minors, customers, students) before publishing. Verify the
output manually before sharing. Automated blur is a strong deterrent, not a
legal guarantee of anonymity: extreme angles, reflections, tiny faces, text
and distinctive clothing can still identify someone.

**Outputs**

- `blurred_<name>.png` for each uploaded image.
- `blurred_<name>.mp4` for an uploaded video (silent: audio is dropped on
  purpose, which also removes voice identification).
"""
        ),
        code(
            """
import platform
import subprocess

import torch

print("Python:", platform.python_version())
print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    print("GPU:", props.name)
    print("VRAM:", round(props.total_memory / 1024**3, 1), "GB")
    print(
        subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
        ).stdout.strip()
    )
else:
    print("No GPU detected. Running on CPU (fine for images, slower for video).")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
"""
        ),
        code(
            """
# facenet-pytorch provides MTCNN; opencv handles video frames.
%pip install -q -U facenet-pytorch opencv-python-headless

print("facenet-pytorch and opencv installed.")
"""
        ),
        md(
            """
If the import in the next cell fails with `ModuleNotFoundError`, use
`Runtime -> Restart session` and then run the notebook from the top. The
install cell can be skipped on later runs.
"""
        ),
        code(
            """
import random
import time
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from facenet_pytorch import MTCNN
from PIL import Image

# facenet-pytorch ships legacy (non-zip) checkpoints. PyTorch 2.6+ defaults
# torch.load to weights_only=True, which refuses them, so default to False for
# the library's own bundled/downloaded weight files.
_torch_load = torch.load


def _torch_load_compat(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _torch_load(*args, **kwargs)


torch.load = _torch_load_compat

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)
if device.type == "cuda":
    print("Running on:", torch.cuda.get_device_name(0))
"""
        ),
        md(
            """
## Face detector

`keep_all=True` returns every face in the image, not just the largest one.
`min_face_size=20` ignores faces smaller than about 20 pixels. The detector
returns `(boxes, probs)` where `boxes` is `(N, 4)` in `[x1, y1, x2, y2]` pixels
and `probs` is the confidence per face.
"""
        ),
        code(
            """
mtcnn = MTCNN(
    keep_all=True,
    min_face_size=20,
    thresholds=[0.6, 0.7, 0.7],
    factor=0.709,
    device=device,
)

# Settings used for every image and video frame.
MODE = "blur"          # "blur", "pixelate" or "black"
MARGIN = 0.35          # expand each face box by this fraction of its size
STRENGTH = 0.06        # blur radius as a fraction of the shorter box side
FEATHER = 0.25         # soft edge of the mask (0 = hard edge)
SHAPE = "ellipse"      # "ellipse" looks natural for faces; "rect" is stricter
PIXEL_BLOCK = None     # None = auto (1/10 of the shorter box side)
MIN_PROB = 0.85        # ignore detections below this confidence

print("MTCNN ready on", device, "| mode:", MODE)
"""
        ),
        md(
            """
## Helper functions

The next cell is `blurkit.py` from this repository, embedded so the notebook
works on its own in Colab. It contains the box expansion, box/Gaussian blur,
pixelation, feathered elliptical masks and the `blur_faces` pipeline, all in
plain NumPy. The same file is unit-tested in the repository
(`python -m unittest discover -s tests -t .`).
"""
        ),
        code(
            "# --- blurkit.py (embedded; tools/build_notebook.py keeps this in sync) ---\n"
            + helpers
            + "# --- end blurkit.py ---"
        ),
        code(
            """
def detect_faces(image):
    # Return a list of (x1, y1, x2, y2) boxes for confident detections.
    pil = image if isinstance(image, Image.Image) else Image.fromarray(image)
    boxes, probs = mtcnn.detect(pil)
    if boxes is None:
        return []
    found = []
    for box, prob in zip(boxes, probs):
        if prob is None:
            continue
        prob = float(prob)
        if not np.isfinite(prob) or prob < MIN_PROB:
            continue
        # MTCNN returns boxes as an object array; convert each one to floats.
        box = np.asarray(box, dtype=float).reshape(-1)
        if box.shape[0] != 4 or not np.all(np.isfinite(box)):
            continue
        found.append(tuple(float(v) for v in box))
    return found


def draw_boxes(image, boxes, color=(255, 40, 40), thickness=2):
    # Draw rectangles on a copy of an RGB image (for the "detected" preview).
    out = np.asarray(image).copy()
    height, width = out.shape[:2]
    for x1, y1, x2, y2 in boxes:
        xa, ya = max(0, int(x1)), max(0, int(y1))
        xb, yb = min(width - 1, int(x2)), min(height - 1, int(y2))
        if xb <= xa or yb <= ya:
            continue
        out[ya:min(height, ya + thickness), xa:xb] = color
        out[max(0, yb - thickness):yb, xa:xb] = color
        out[ya:yb, xa:min(width, xa + thickness)] = color
        out[ya:yb, max(0, xb - thickness):xb] = color
    return out


def obscure(image, boxes):
    return blur_faces(
        image,
        boxes,
        mode=MODE,
        margin=MARGIN,
        strength=STRENGTH,
        feather=FEATHER,
        pixel_block=PIXEL_BLOCK,
        shape=SHAPE,
    )


print("Helpers ready.")
"""
        ),
        md(
            """
## Upload files

Run the next cell and pick one or more photos, and optionally a short video.
Everything you upload stays in this Colab runtime; nothing is sent anywhere
else.
"""
        ),
        code(
            """
from google.colab import files

uploaded = files.upload()
paths = list(uploaded.keys())
print("Uploaded:", paths)
"""
        ),
        md(
            """
## Preview one photo

The first image is processed here: red boxes show the detections, the third
panel shows the result that will be saved.
"""
        ),
        code(
            """
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv"}
image_paths = [p for p in paths if Path(p).suffix.lower() in IMG_EXTS]
video_paths = [p for p in paths if Path(p).suffix.lower() in VIDEO_EXTS]
print("Images:", image_paths)
print("Videos:", video_paths)

if image_paths:
    first = image_paths[0]
    image = Image.open(first).convert("RGB")
    image_np = np.asarray(image)
    t0 = time.perf_counter()
    boxes = detect_faces(image)
    elapsed = time.perf_counter() - t0
    obscured = obscure(image_np, boxes)
    print(f"{first}: {len(boxes)} face(s) detected in {elapsed * 1000:.0f} ms")

    fig, axes = plt.subplots(1, 3, figsize=(16, 6))
    axes[0].imshow(image_np)
    axes[0].set_title("Original")
    axes[1].imshow(draw_boxes(image_np, boxes))
    axes[1].set_title(f"Detected: {len(boxes)}")
    axes[2].imshow(obscured)
    axes[2].set_title("Obscured")
    for ax in axes:
        ax.axis("off")
    plt.tight_layout()
    plt.show()
else:
    print("No image uploaded - skipping the single photo preview.")
"""
        ),
        md(
            """
## Process all uploaded photos

Every image gets its own `blurred_<name>.png`. The preview below shows up to
four before/after pairs.
"""
        ),
        code(
            """
results = []
for name in image_paths:
    img = Image.open(name).convert("RGB")
    arr = np.asarray(img)
    boxes = detect_faces(img)
    clean = obscure(arr, boxes)
    out_path = f"blurred_{Path(name).stem}.png"
    Image.fromarray(clean).save(out_path)
    results.append((name, out_path, len(boxes)))
    print(f"{name}: {len(boxes)} face(s) -> {out_path}")

if results:
    shown = results[:4]
    fig, axes = plt.subplots(len(shown), 2, figsize=(10, 4 * len(shown)), squeeze=False)
    for row, (name, out_path, count) in enumerate(shown):
        axes[row, 0].imshow(Image.open(name).convert("RGB"))
        axes[row, 0].set_title(f"Original: {name}")
        axes[row, 1].imshow(Image.open(out_path).convert("RGB"))
        axes[row, 1].set_title(f"Obscured ({count} faces): {out_path}")
        axes[row, 0].axis("off")
        axes[row, 1].axis("off")
    plt.tight_layout()
    plt.show()
else:
    print("No images to process.")
"""
        ),
        md(
            """
## Process a video (optional)

Each frame is read with OpenCV, faces are detected with MTCNN, obscured with
the same settings, and written to `blurred_<name>.mp4`. Audio is dropped on
purpose: a silent clip removes voice identification too.

MTCNN runs once per frame, so on a T4 expect roughly 10-25 fps of processing
depending on resolution. A 30-second 30 fps clip can take a few minutes. Test
with a short clip first.
"""
        ),
        code(
            """
if video_paths:
    video_path = video_paths[0]
    out_video = f"blurred_{Path(video_path).stem}.mp4"

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"{video_path}: {width}x{height} @ {fps:.1f} fps, {total} frames")

    writer = cv2.VideoWriter(out_video, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    frame_index = 0
    total_faces = 0
    t0 = time.perf_counter()
    try:
        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            boxes = detect_faces(Image.fromarray(frame_rgb))
            total_faces += len(boxes)
            clean = obscure(frame_rgb, boxes)
            writer.write(cv2.cvtColor(clean, cv2.COLOR_RGB2BGR))
            frame_index += 1
            if frame_index % 50 == 0:
                elapsed = time.perf_counter() - t0
                print(f"  frame {frame_index}/{total}  ({frame_index / max(elapsed, 1e-6):.1f} fps)")
    finally:
        cap.release()
        writer.release()

    elapsed = time.perf_counter() - t0
    print(f"Done: {frame_index} frames, {total_faces} face detections, {elapsed:.1f}s -> {out_video}")
else:
    print("No video uploaded - skipping video processing.")
"""
        ),
        md("## Save to Google Drive (optional)"),
        code(
            """
# from google.colab import drive
# import shutil
# drive.mount("/content/drive")
# outputs = [f"blurred_{Path(p).stem}.png" for p in image_paths]
# outputs += [f"blurred_{Path(p).stem}.mp4" for p in video_paths[:1]]
# for name in outputs:
#     if Path(name).exists():
#         shutil.copy(name, f"/content/drive/MyDrive/{name}")
# print("Copied results to My Drive")
"""
        ),
        md(
            """
## Tuning, troubleshooting and limits

**Settings**

- `MODE`: `blur` (natural), `pixelate` (classic mosaic) or `black` (strongest
  and unmistakable).
- `MARGIN`: raise it to 0.5-0.6 if hair, ears or chin still show around the
  blur. The box is expanded before the elliptical mask is applied.
- `STRENGTH`: blur radius as a fraction of the face box. 0.06 is strong; 0.1
  is nearly unrecognisable.
- `SHAPE = "rect"` obscures the full expanded box instead of an ellipse. Use
  it if you want zero chance of face corners showing.
- `MIN_PROB`: lower it to 0.6-0.7 to catch more borderline faces (more false
  positives, which only means blurring something that is not a face).

**Troubleshooting**

- `No GPU detected` -> Runtime -> Change runtime type -> T4 GPU. The notebook
  still works on CPU.
- `ModuleNotFoundError: facenet_pytorch` -> run the `%pip install` cell again,
  then Runtime -> Restart session, then run from the top.
- A face was missed -> it may be very small (raise image resolution or lower
  `min_face_size` to 12), heavily turned, or in poor light. Check the
  "Detected" preview panel carefully.
- Video output does not play in some players -> OpenCV writes `mp4v`, which
  most players and browsers accept. If not, re-encode with
  `!ffmpeg -i blurred_clip.mp4 -c:v libx264 -pix_fmt yuv420p blurred_clip_h264.mp4`.
- Out of memory on very large photos -> resize to about 2000 px on the long
  side before detecting.

**Limits**

- Automated blur is not a guarantee of anonymity. Always review the result
  before publishing, and also check reflections, screens, documents, badges
  and name tags.
- The video output has no audio track by design.
"""
        ),
    ]


def build_notebook() -> dict:
    return {
        "cells": build_cells(),
        "metadata": {
            "accelerator": "GPU",
            "colab": {"gpuType": "T4", "provenance": [], "toc_visible": True},
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def render() -> str:
    return json.dumps(build_notebook(), indent=1, ensure_ascii=False) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Build the Colab notebook")
    parser.add_argument("--check", action="store_true", help="only check that the notebook is up to date")
    args = parser.parse_args()

    text = render()
    if args.check:
        if not NOTEBOOK.exists():
            print(f"{NOTEBOOK} is missing", file=sys.stderr)
            return 1
        if NOTEBOOK.read_text(encoding="utf-8") != text:
            print(f"{NOTEBOOK} is out of date; run python tools/build_notebook.py", file=sys.stderr)
            return 1
        print(f"{NOTEBOOK} is up to date")
        return 0

    NOTEBOOK.parent.mkdir(parents=True, exist_ok=True)
    NOTEBOOK.write_text(text, encoding="utf-8", newline="\n")
    print(f"Wrote {NOTEBOOK}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
