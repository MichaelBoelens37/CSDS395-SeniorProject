#!/usr/bin/env python3
"""
check_my_photo.py - demo: how detectable is the person in one photo, and why?

Give it a photo (for example one taken on a phone). It reports:
  * the detection score: YOLO's confidence that a person is in the photo
  * which body regions YOLO relies on most. It covers each region (head,
    torso/clothing, arms, legs, background) and measures how much the score drops.
  * a heatmap of the areas that matter most (a grey patch slid over the photo)
  * simple measurements (brightness, sharpness, size, clothing colour, contrast
    with the background), compared with the images in your analysis results
    if results.csv exists
and saves one summary image, <photo name>_detection_report.png.

Run
  python check_my_photo.py --image my_photo.jpg
  python check_my_photo.py --image my_photo.jpg --results path/to/results_YOLO/results.csv

This is a demo: one photo, one model (YOLOv8n), simple body regions from a pose model.
"""
import argparse
import math
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# ---- settings (same as the analysis script) ------------------------------------------------
DEFAULT_RESULTS = r"C:\Users\ishmi\OneDrive\Desktop\CSDS395-SeniorProject\results_YOLO\results.csv"
YOLO_WEIGHTS = "yolov8n.pt"
POSE_WEIGHTS = "yolov8n-pose.pt"
IMGSZ = 640
MIN_CONF = 0.01
DETECT_THRESHOLD = 0.25
MAX_SIDE = 1280                     # phone photos are shrunk to this first (faster, same result)
REGION_COLORS = {"head": "#2a78d6", "torso / clothing": "#eb6834", "arms": "#1baf7a",
                 "legs": "#eda100", "background": "#9a9a94"}

# COCO keypoint ids used by the YOLO pose model
NOSE, L_EYE, R_EYE, L_EAR, R_EAR = 0, 1, 2, 3, 4
L_SH, R_SH, L_EL, R_EL, L_WR, R_WR = 5, 6, 7, 8, 9, 10
L_HIP, R_HIP, L_KN, R_KN, L_AN, R_AN = 11, 12, 13, 14, 15, 16
KP_MIN_CONF = 0.5


# ============================================================================================
# loading
# ============================================================================================
def load_photo(path):
    """Read a photo the right way up (phones store rotation in EXIF) as a BGR array."""
    try:
        import pillow_heif  # optional: lets PIL open iPhone .HEIC photos
        pillow_heif.register_heif_opener()
    except ImportError:
        pass
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    s = MAX_SIDE / max(im.size)
    if s < 1:
        im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
    return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)


class Models:
    def __init__(self, device=None):
        from ultralytics import YOLO
        import torch
        self.device = device or (0 if torch.cuda.is_available() else "cpu")
        self.det = YOLO(YOLO_WEIGHTS)
        self.pose_model = YOLO(POSE_WEIGHTS)

    def detect(self, images, batch=16):
        """list of BGR arrays -> list of (best person confidence, best box or None)."""
        out = []
        for s in range(0, len(images), batch):
            for r in self.det.predict(images[s:s + batch], conf=MIN_CONF, classes=[0], imgsz=IMGSZ,
                                      device=self.device, verbose=False):
                if r.boxes is None or len(r.boxes) == 0:
                    out.append((0.0, None))
                    continue
                conf = r.boxes.conf.cpu().numpy()
                i = int(conf.argmax())
                out.append((float(conf[i]), r.boxes.xyxy.cpu().numpy()[i].tolist()))
        return out

    def conf(self, images):
        return np.array([c for c, _ in self.detect(images)], dtype=np.float32)

    def pose(self, img, box):
        """17 keypoints (x, y, confidence) of the person that best overlaps `box`, or None."""
        r = self.pose_model.predict(img, conf=0.1, imgsz=IMGSZ, device=self.device, verbose=False)[0]
        if r.keypoints is None or r.boxes is None or len(r.boxes) == 0:
            return None
        boxes = r.boxes.xyxy.cpu().numpy()
        kp = r.keypoints.data.cpu().numpy()          # (n, 17, 3)
        i = int(np.argmax([iou(b, box) for b in boxes])) if box is not None else 0
        return kp[i]


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])  # noqa: E731
    return inter / (area(a) + area(b) - inter + 1e-9)


# ============================================================================================
# body regions
# ============================================================================================
def region_masks(shape, box, kp):
    """Masks for head, torso / clothing, arms, legs and background.
    Uses pose keypoints when available; otherwise slices the person box
    (top 18% head, 18-55% torso, 55-100% legs)."""
    H, W = shape
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
    masks = {}

    def ok(*ids):
        return kp is not None and all(kp[i, 2] >= KP_MIN_CONF for i in ids)

    def pt(i):
        return tuple(int(round(v)) for v in kp[i, :2])

    if kp is not None and (ok(L_SH, R_SH) or ok(NOSE)):
        unit = (np.linalg.norm(kp[L_SH, :2] - kp[R_SH, :2]) if ok(L_SH, R_SH) else (x2 - x1) * 0.35)
        unit = max(unit, 8)
        face = [i for i in (NOSE, L_EYE, R_EYE, L_EAR, R_EAR) if ok(i)]
        m = np.zeros(shape, np.uint8)
        if face:
            c = kp[face, :2].mean(0)
            cv2.circle(m, (int(c[0]), int(c[1])), int(0.45 * unit), 1, -1)
        masks["head"] = m
        m = np.zeros(shape, np.uint8)
        if ok(L_SH, R_SH):
            if ok(L_HIP, R_HIP):
                poly = [pt(L_SH), pt(R_SH), pt(R_HIP), pt(L_HIP)]
            else:   # selfie / half-body photo: torso runs down to the bottom of the box
                bottom = min(y2, int(max(kp[L_SH, 1], kp[R_SH, 1]) + 1.6 * unit))
                poly = [pt(L_SH), pt(R_SH), (pt(R_SH)[0], bottom), (pt(L_SH)[0], bottom)]
            cv2.fillPoly(m, [np.array(poly, np.int32)], 1)
            m = cv2.dilate(m, np.ones((int(0.15 * unit) * 2 + 1,) * 2, np.uint8))
        masks["torso / clothing"] = m
        m = np.zeros(shape, np.uint8)
        for chain in ((L_SH, L_EL, L_WR), (R_SH, R_EL, R_WR)):
            for a, b in zip(chain[:-1], chain[1:]):
                if ok(a, b):
                    cv2.line(m, pt(a), pt(b), 1, max(2, int(0.3 * unit)))
        masks["arms"] = m
        m = np.zeros(shape, np.uint8)
        for chain in ((L_HIP, L_KN, L_AN), (R_HIP, R_KN, R_AN)):
            for a, b in zip(chain[:-1], chain[1:]):
                if ok(a, b):
                    cv2.line(m, pt(a), pt(b), 1, max(2, int(0.4 * unit)))
        masks["legs"] = m
        masks = {k: v.astype(bool) for k, v in masks.items()}
    else:
        h = y2 - y1
        cuts = [y1, y1 + round(0.18 * h), y1 + round(0.55 * h), y2]
        for name, (a, b) in zip(["head", "torso / clothing", "legs"], zip(cuts[:-1], cuts[1:])):
            m = np.zeros(shape, bool)
            m[a:b, x1:x2] = True
            masks[name] = m

    taken = np.zeros(shape, bool)                  # each pixel belongs to one region only
    for name in ["head", "torso / clothing", "arms", "legs"]:
        if name in masks:
            masks[name] &= ~taken
            taken |= masks[name]
    bg = np.ones(shape, bool)
    bg[y1:y2, x1:x2] = False
    masks["background"] = bg
    return {k: v for k, v in masks.items() if v.mean() >= 0.003}


# ============================================================================================
# measurements
# ============================================================================================
def colour_name(bgr):
    h, s, v = cv2.cvtColor(np.uint8([[bgr]]), cv2.COLOR_BGR2HSV)[0, 0].astype(int)
    if v < 50:
        return "black"
    if s < 40:
        return "white" if v > 200 else "grey"
    for limit, name in ((8, "red"), (20, "orange"), (33, "yellow"), (78, "green"), (100, "cyan"),
                        (130, "blue"), (150, "purple"), (172, "pink"), (180, "red")):
        if h < limit:
            return name
    return "red"


def measurements(img, box, masks):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    H, W = gray.shape
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    inside = gray[max(0, y1):y2, max(0, x1):x2]
    outside = np.ones_like(gray, bool)
    outside[max(0, y1):y2, max(0, x1):x2] = False
    m = dict(
        brightness=float(gray.mean()),
        contrast=float(gray.std()),
        sharpness_log=float(np.log1p(cv2.Laplacian(gray, cv2.CV_32F).var())),
        person_height_px=(y2 - y1) * IMGSZ / max(H, W),
        person_area_frac=(x2 - x1) * (y2 - y1) / (H * W),
        person_bg_contrast=float(abs(inside.mean() - gray[outside].mean())) if outside.any() else np.nan,
    )
    torso = masks.get("torso / clothing")
    if torso is not None and torso.any():
        mean_bgr = img[torso].mean(0)
        m["clothing_colour"] = colour_name(mean_bgr)
        m["clothing_bg_contrast"] = float(abs(gray[torso].mean() - gray[outside].mean())) if outside.any() else np.nan
    return m


LABELS = {"brightness": "brightness", "contrast": "contrast", "sharpness_log": "sharpness",
          "person_height_px": "your size in the photo (px as YOLO sees it)",
          "person_area_frac": "share of the photo you fill",
          "person_bg_contrast": "contrast between you and the background"}


def compare_with_results(m, results_csv):
    """For each measurement: where this photo falls among the analysed people photos,
    and how often analysed photos with similar values were detected."""
    p = Path(results_csv)
    if not p.exists():
        return []
    df = pd.read_csv(p)
    df = df[df.has_person == 1]
    lines = []
    for k, label in LABELS.items():
        if k not in df or pd.isna(m.get(k)):
            continue
        vals = df[k].dropna()
        if len(vals) < 20:
            continue
        pct = (vals < m[k]).mean()
        lo, hi = vals.quantile(max(0, pct - 0.1)), vals.quantile(min(1, pct + 0.1))
        near = df[(df[k] >= lo) & (df[k] <= hi)]
        lines.append((label, pct, near.detected.mean(), len(near)))
    return lines


# ============================================================================================
# experiments on this one photo
# ============================================================================================
def region_drops(img, masks, models):
    blurred = cv2.GaussianBlur(img, (0, 0), sigmaX=max(img.shape[:2]) / 30)
    variants, names = [], []
    for name, m in masks.items():
        for fill in ("grey", "blur"):
            v = img.copy()
            v[m] = 128 if fill == "grey" else blurred[m]
            variants.append(v)
            names.append(name)
    confs = models.conf(variants)
    out = {}
    for name in masks:
        c = confs[[i for i, n in enumerate(names) if n == name]]
        out[name] = float(c.mean())
    return out


def occlusion_map(img, models, base, grid=12):
    H, W = img.shape[:2]
    ph, pw = math.ceil(2 * H / grid), math.ceil(2 * W / grid)
    spots = [(round(i * H / grid), round(j * W / grid)) for i in range(grid - 1) for j in range(grid - 1)]
    variants = []
    for y, x in spots:
        v = img.copy()
        v[y:y + ph, x:x + pw] = 128
        variants.append(v)
    heat, cnt = np.zeros((H, W), np.float32), np.zeros((H, W), np.float32)
    for (y, x), c in zip(spots, models.conf(variants)):
        heat[y:y + ph, x:x + pw] += base - c
        cnt[y:y + ph, x:x + pw] += 1
    return heat / np.maximum(cnt, 1)


# ============================================================================================
# output
# ============================================================================================
def save_report(img, box, masks, base, after, heat, out_path):
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    fig, axes = plt.subplots(1, 3, figsize=(17, 6.2), gridspec_kw=dict(width_ratios=[1, 1, 1.1]))

    ax = axes[0]
    overlay = rgb.astype(np.float32).copy()
    for name, m in masks.items():
        if name == "background":
            continue
        col = np.array([int(REGION_COLORS[name][i:i + 2], 16) for i in (1, 3, 5)], np.float32)
        overlay[m] = 0.55 * overlay[m] + 0.45 * col
    ax.imshow(overlay.astype(np.uint8))
    if box is not None:
        x1, y1, x2, y2 = box
        ax.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, lw=2.5, ec="white"))
        ax.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, lw=1.2, ec="black"))
    handles = [plt.Rectangle((0, 0), 1, 1, color=REGION_COLORS[n]) for n in masks if n != "background"]
    ax.legend(handles, [n for n in masks if n != "background"], loc="lower left", fontsize=8, framealpha=0.85)
    ax.set_title("YOLO's person box and the body regions tested")

    ax = axes[1]
    ax.imshow(rgb)
    im = ax.imshow(np.clip(heat, 0, None), cmap="Reds", alpha=0.6, vmin=0, vmax=max(float(heat.max()), 1e-6))
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02, label="score drop when this area is covered")
    ax.set_title("Areas that matter most (darker red = more)")
    for a in axes[:2]:
        a.axis("off")

    ax = axes[2]
    names = sorted(after, key=lambda n: base - after[n])
    drops = [base - after[n] for n in names]
    ax.barh(names, drops, color=[REGION_COLORS[n] for n in names], height=0.6)
    for i, (n, d) in enumerate(zip(names, drops)):
        ax.text(max(d, 0) + 0.01, i, f"−{d:.2f}  (score {after[n]:.2f})", va="center", fontsize=9)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlim(min(0, min(drops)) - 0.02, max(0.3, max(drops) + 0.3))
    ax.set_xlabel("drop in detection score when the region is covered (grey + blur average)")
    ax.set_title("Which regions YOLO relies on most")
    ax.spines[["top", "right"]].set_visible(False)

    verdict = "DETECTED" if base >= DETECT_THRESHOLD else "NOT DETECTED"
    fig.suptitle(f"Detection score {base:.2f}  →  {verdict} (cutoff {DETECT_THRESHOLD})",
                 fontsize=15, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", required=True, help="the photo to check")
    ap.add_argument("--results", default=DEFAULT_RESULTS, help="results.csv from person_detection_analysis.py")
    ap.add_argument("--out", default=None, help="where to save the report image")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    img = load_photo(args.image)
    models = Models(args.device)
    base, box = models.detect([img])[0]

    print("\n" + "=" * 64)
    print(f" Detection score: {base:.2f}  "
          f"({'detected' if base >= DETECT_THRESHOLD else 'NOT detected'} at YOLO's {DETECT_THRESHOLD} cutoff)")
    print("=" * 64)
    if box is None:
        print(" YOLO found no person-like shape at all in this photo.")
        return

    kp = models.pose(img, box)
    masks = region_masks(img.shape[:2], box, kp)
    after = region_drops(img, masks, models)
    heat = occlusion_map(img, models, base)
    m = measurements(img, box, masks)

    print("\n Which regions YOLO relies on most (score when covered):")
    for name in sorted(after, key=lambda n: after[n]):
        d = base - after[name]
        flag = "  <- now missed" if after[name] < DETECT_THRESHOLD <= base else ""
        print(f"   {name:<18} {base:.2f} -> {after[name]:.2f}   (drop {d:+.2f}){flag}")
    top = min(after, key=lambda n: after[n])
    print(f"\n Most important region: {top}")

    print("\n About this photo:")
    if "clothing_colour" in m:
        print(f"   clothing on your torso looks mostly {m['clothing_colour']}")
    print(f"   you are {m['person_height_px']:.0f} px tall as YOLO sees the photo "
          f"and fill {m['person_area_frac']:.0%} of it")
    print(f"   brightness {m['brightness']:.0f}/255, contrast with background {m['person_bg_contrast']:.0f}")

    comp = compare_with_results(m, args.results)
    if comp:
        print(f"\n Compared with the analysed people photos ({args.results}):")
        for label, pct, rate, n in comp:
            print(f"   {label}: higher than {pct:.0%} of them; "
                  f"similar photos were detected {rate:.0%} of the time (n={n})")
    else:
        print("\n (No results.csv found, so no comparison with the analysed photos.)")

    out = Path(args.out) if args.out else Path(args.image).with_name(Path(args.image).stem + "_detection_report.png")
    save_report(img, box, masks, base, after, heat, out)
    print(f"\n Report image saved to: {out}\n")


if __name__ == "__main__":
    main()