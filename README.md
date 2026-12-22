# colab-face-blur

Blur, pixelate or black out every face in your photos and videos before you
share them. Runs in Google Colab (Tesla T4, or CPU for images).

| Step | Tool |
| --- | --- |
| Face detection (multiple faces per frame) | MTCNN from `facenet-pytorch` |
| Blur / pixelate / blackout with a feathered elliptical mask | `blurkit.py` (pure NumPy, unit-tested) |
| Video reading and writing | OpenCV (`opencv-python-headless`) |

## Open in Colab

1. Push this repository to GitHub.
2. Open `notebooks/face_blur_t4.ipynb` in Colab. Direct link once pushed:

   ```text
   https://colab.research.google.com/github/<your-username>/colab-face-blur/blob/main/notebooks/face_blur_t4.ipynb
   ```

3. In Colab choose **Runtime -> Change runtime type -> T4 GPU** (optional; the
   notebook also works on CPU).
4. Upload one or more photos and optionally a short video.

## What the notebook does

1. Checks the GPU and installs `facenet-pytorch` and `opencv-python-headless`.
2. Creates an MTCNN detector that finds **all** faces per image (`keep_all=True`).
3. Shows a preview of the first photo: original, detected boxes, obscured.
4. Processes every uploaded photo and saves `blurred_<name>.png`, with a
   before/after preview grid.
5. Processes an uploaded video frame by frame and saves a silent
   `blurred_<name>.mp4` (audio is dropped on purpose).
6. Optional cell to copy the outputs to Google Drive.

## Settings

| Setting | Default | Meaning |
| --- | --- | --- |
| `MODE` | `"blur"` | `"blur"` (Gaussian-like), `"pixelate"` (mosaic) or `"black"`. |
| `MARGIN` | `0.35` | Expand each face box by this fraction of its size before masking. Raise it if hair/ears still show. |
| `STRENGTH` | `0.06` | Blur radius as a fraction of the shorter box side. |
| `FEATHER` | `0.25` | Soft edge of the mask as a fraction of its radius (`0` = hard edge). |
| `SHAPE` | `"ellipse"` | Elliptical mask looks natural for faces; `"rect"` obscures the full expanded box. |
| `PIXEL_BLOCK` | `None` | Pixelation block size; `None` = 1/10 of the shorter box side. |
| `MIN_PROB` | `0.85` | Ignore detections below this confidence. |

## How the blur works

- **Detection.** MTCNN returns `[x1, y1, x2, y2]` boxes and confidences for
  every face; boxes below `MIN_PROB` are ignored.
- **Expansion.** `expand_box` grows each box by `MARGIN` of its width/height
  and clamps it to the image.
- **Obscuring.** The expanded box is cropped and blurred (`gaussian_blur` =
  three passes of a box blur computed with cumulative sums), pixelated, or
  zeroed. Blurring only the crop means pixels outside the face box can never
  bleed into the result.
- **Masking.** `feather_mask` builds an elliptical (or rectangular) mask that
  is 1 in the centre and fades smoothly to 0 over the outer `FEATHER` part of
  the radius, so there is no visible hard rectangle edge. The obscured crop is
  blended into the original through this mask.

## Good-faith use

This project is for protecting people's privacy before publishing photos or
videos: bystanders, minors, customers, students, patients. Automated blur is a
strong deterrent, **not** a guarantee of anonymity. Review every result before
sharing, and also check reflections, screens, documents, badges and name tags.
Do not use it to hide identities while doing something harmful.

## Repository layout

```text
colab-face-blur/
  blurkit.py                     pure-NumPy helpers (box blur, Gaussian, pixelate, mask, blur_faces)
  notebooks/face_blur_t4.ipynb   the Colab notebook (self-contained)
  tools/build_notebook.py        rebuilds the notebook; embeds blurkit.py verbatim
  tests/test_blurkit.py          unit tests for the helpers
  requirements.txt
```

The notebook embeds `blurkit.py` so it works standalone in Colab. If you edit
`blurkit.py`, rebuild the notebook:

```bash
python tools/build_notebook.py
```

## Local tests

The helpers only need NumPy, so they can be tested without torch or a GPU:

```bash
pip install numpy
python -m unittest discover -s tests -t . -v
python tools/build_notebook.py --check
```

The detector and video cells (MTCNN, OpenCV) are written for Colab and are not
executed by the local test suite.

## License

[MIT](LICENSE)
