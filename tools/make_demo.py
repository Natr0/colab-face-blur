#!/usr/bin/env python3
"""Regenerate the demo images in docs/ with real MTCNN detections.

    pip install numpy pillow matplotlib facenet-pytorch
    python tools/make_demo.py

Uses the same detector settings and blurkit.py calls as the notebook (on CPU)
and writes:

    docs/demo-blur.png    original | detected boxes | blurred
    docs/demo-modes.png   blur | pixelate | black on a second photo
    docs/demo-mask.png    feathered ellipse, hard ellipse and rectangle masks
"""
from __future__ import annotations

import sys
import tempfile
import urllib.request
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from blurkit import blur_faces, feather_mask  # noqa: E402

DOCS = ROOT / "docs"
BASE = "https://raw.githubusercontent.com/ultralytics/assets/main/im"
MODE = "blur"
MARGIN = 0.35
STRENGTH = 0.06
FEATHER = 0.25
SHAPE = "ellipse"
PIXEL_BLOCK = None
MIN_PROB = 0.85

TITLE = dict(fontsize=14, fontweight="bold", color="#0b1220", pad=10)
SUBTITLE = dict(fontsize=10.5, color="#57606a")


def download(url: str, dest: Path) -> Path:
    if not dest.exists():
        print("downloading", url)
        urllib.request.urlretrieve(url, dest)
    return dest


def detect_faces(mtcnn, image):
    boxes, probs = mtcnn.detect(image)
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


def draw_boxes(image, boxes, color=(255, 40, 40), thickness=4):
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


def obscure(image, boxes, mode=MODE):
    return blur_faces(
        image,
        boxes,
        mode=mode,
        margin=MARGIN,
        strength=STRENGTH,
        feather=FEATHER,
        pixel_block=PIXEL_BLOCK,
        shape=SHAPE,
    )


def save_panels(images, titles, subtitles, out_path: Path, figsize=(15, 5.8)):
    fig, axes = plt.subplots(1, len(images), figsize=figsize, facecolor="white")
    if len(images) == 1:
        axes = [axes]
    for ax, image, title, subtitle in zip(axes, images, titles, subtitles):
        if image.ndim == 2:
            ax.imshow(image, cmap="gray", vmin=0, vmax=1)
        else:
            ax.imshow(image)
        ax.set_title(title, **TITLE)
        ax.text(0.5, -0.03, subtitle, transform=ax.transAxes, ha="center", va="top", **SUBTITLE)
        ax.axis("off")
    plt.tight_layout()
    fig.savefig(out_path, dpi=130, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print("wrote", out_path.relative_to(ROOT))


def main() -> None:
    # facenet-pytorch ships legacy (non-zip) checkpoints; PyTorch 2.6+ defaults
    # torch.load to weights_only=True, which refuses them.
    _original_torch_load = torch.load

    def _torch_load_legacy(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return _original_torch_load(*args, **kwargs)

    torch.load = _torch_load_legacy

    from facenet_pytorch import MTCNN

    DOCS.mkdir(exist_ok=True)
    torch.manual_seed(42)
    mtcnn = MTCNN(keep_all=True, min_face_size=20, thresholds=[0.6, 0.7, 0.7], factor=0.709, device="cpu")

    with tempfile.TemporaryDirectory(prefix="blur-demo-") as tmp:
        tmp_dir = Path(tmp)

        # --- photo 1: original | detected | blurred ---------------------------
        photo1 = Image.open(download(f"{BASE}/zidane.jpg", tmp_dir / "zidane.jpg")).convert("RGB")
        arr1 = np.asarray(photo1)
        boxes1 = detect_faces(mtcnn, photo1)
        print("zidane.jpg faces:", len(boxes1), [tuple(round(v) for v in b) for b in boxes1])
        blurred1 = obscure(arr1, boxes1)
        save_panels(
            [arr1, draw_boxes(arr1, boxes1), blurred1],
            ["Original", f"Detected: {len(boxes1)} faces", "Obscured (blur)"],
            [
                f"{arr1.shape[1]}×{arr1.shape[0]} px photo",
                f"MTCNN · MIN_PROB = {MIN_PROB} · red = boxes",
                f"MODE={MODE} · MARGIN={MARGIN} · STRENGTH={STRENGTH} · FEATHER={FEATHER}",
            ],
            DOCS / "demo-blur.png",
        )

        # --- photo 2: blur | pixelate | black ---------------------------------
        photo2 = Image.open(download(f"{BASE}/bus.jpg", tmp_dir / "bus.jpg")).convert("RGB")
        arr2 = np.asarray(photo2)
        boxes2 = detect_faces(mtcnn, photo2)
        print("bus.jpg faces:", len(boxes2), [tuple(round(v) for v in b) for b in boxes2])
        variants = [
            obscure(arr2, boxes2, "blur"),
            obscure(arr2, boxes2, "pixelate"),
            obscure(arr2, boxes2, "black"),
        ]
        save_panels(
            variants,
            ["MODE = blur", "MODE = pixelate", "MODE = black"],
            [
                "Gaussian-like blur, feathered ellipse",
                "auto block = 1/10 of the shorter box side",
                "zeros inside the feathered mask",
            ],
            DOCS / "demo-modes.png",
        )

        # --- mask visualisation ----------------------------------------------
        size = 161
        masks = [
            feather_mask(size, size, feather=0.25, shape="ellipse"),
            feather_mask(size, size, feather=0.0, shape="ellipse"),
            feather_mask(size, size, feather=0.25, shape="rect"),
        ]
        save_panels(
            masks,
            ["feather_mask(…, 0.25, 'ellipse')", "feather_mask(…, 0.0, 'ellipse')", "feather_mask(…, 0.25, 'rect')"],
            [
                "default: 1 in the core, smoothstep to 0 at the edge",
                "FEATHER = 0 gives a hard mask (1 inside, 0 outside)",
                "SHAPE = 'rect' covers the full expanded box",
            ],
            DOCS / "demo-mask.png",
            figsize=(13, 5.0),
        )


if __name__ == "__main__":
    main()
