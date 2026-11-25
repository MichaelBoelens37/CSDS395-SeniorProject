#!/usr/bin/env python3
"""
person_detection_analysis.py - CSDS 395 senior project, full analysis in one file.

What makes a person easier or harder for YOLO (YOLOv8n) to detect?
Uses INRIA-Person (people in real-world scenes) and VITON-HD (studio photos of
people, plus photos of the clothes alone, which contain no person).

Steps
  [1] pick random images (default 100 per group = 300 total)
  [2] YOLO person confidence + image properties for every image
  [3] group similar-looking images (DINOv2 features + KMeans) and a 2-D UMAP map
  [4] region masking: cover head / torso / arms / legs / background, compare
      with a same-size patch at a random spot, and measure the confidence drop
  [5] sensitivity curves: shrink, darken and blur step by step
  [6] 12 figures + CSVs in the results folder

Run
  python person_detection_analysis.py                  # 300 random images
  python person_detection_analysis.py --per-group 0    # every image
  python person_detection_analysis.py --skip-masking --skip-sensitivity   # fastest

Steps 2 and 3 are cached in the results folder; --fresh recomputes them.
Edit DEFAULT_DATA_DIR / DEFAULT_OUT_DIR below to change where it reads and writes.
"""
import argparse
import cv2
import json
import math
import numpy as np
import pandas as pd
from PIL import Image
from dataclasses import dataclass
from pathlib import Path
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_curve  # noqa: E402

# ======================================================================================
# CONFIG: settings. Edit the paths here to change what the VS Code Run button does.
# ======================================================================================
# ---- paths ---------------------------------------------------------------------------
DEFAULT_DATA_DIR = r"C:\Users\ishmi\OneDrive\Desktop\data"
DEFAULT_OUT_DIR = r"C:\Users\ishmi\OneDrive\Desktop\CSDS395-SeniorProject\results_YOLO"

# ---- models --------------------------------------------------------------------------
YOLO_WEIGHTS = "yolov8n.pt"            # YOLOv8 nano. "yolov8m.pt" is stronger but slower.
DINO_MODEL = "facebook/dinov2-small"   # used only for grouping similar images
INRIA_HF_NAME = "marcelarosalesj/inria-person"

# ---- detection settings --------------------------------------------------------------
IMGSZ = 640               # YOLO resizes every image so its longest side is this many pixels
MIN_CONF = 0.01           # keep even weak boxes, so a miss still has a (low) score
DETECT_THRESHOLD = 0.25   # Ultralytics' default cutoff: at or above = "person detected"

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

# ---- the three image groups and their colours (same colour everywhere) ---------------
GROUP_INRIA = "INRIA people"
GROUP_VITON = "VITON-HD people"
GROUP_CLOTH = "VITON-HD clothing only"
GROUP_ORDER = [GROUP_INRIA, GROUP_VITON, GROUP_CLOTH]
GROUP_COLORS = {GROUP_INRIA: "#2a78d6", GROUP_VITON: "#eb6834", GROUP_CLOTH: "#1baf7a"}
DATASET_COLORS = {"INRIA-Person": "#2a78d6", "VITON-HD": "#eb6834"}

# Fixed categorical order for clusters (so we never need more than 8 cluster colours)
CLUSTER_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100",
                  "#e87ba4", "#008300", "#6250d6", "#e34948"]
MAX_CLUSTERS = len(CLUSTER_COLORS)

# ---- image properties tested against YOLO's confidence -------------------------------
ATTRS = [
    "brightness",          # mean grey level of the whole image (0-255)
    "contrast",            # spread of grey levels
    "sharpness_log",       # log variance of the Laplacian; low = blurry
    "colorfulness",        # Hasler & Suesstrunk colourfulness
    "person_height_px",    # height of the person box *as YOLO sees it* (after resizing to IMGSZ)
    "person_area_frac",    # person box area / image area
    "person_bg_contrast",  # brightness difference between person box and the rest of the image
    "truncated",           # 1 if the person box touches the image edge (person cut off)
]
ATTR_LABELS = {
    "brightness": "Brightness", "contrast": "Contrast", "sharpness_log": "Sharpness (log)",
    "colorfulness": "Colourfulness", "person_height_px": "Person height (px)",
    "person_area_frac": "Person area (fraction)", "person_bg_contrast": "Person vs background contrast",
    "truncated": "Cut off at edge",
}

# ---- VITON-HD body-part labels (image-parse-v3 PNGs) ---------------------------------
# Label ids follow VITON-HD's own grouping. Ids 10 and 11 are left out on purpose:
# VITON-HD treats them as background / noise.
VITON_PARTS = {
    "head": [1, 2, 4, 13],                         # hat, hair, sunglasses, face
    "torso / shirt": [5, 6, 7],                    # upper clothes, dress, coat
    "arms": [3, 14, 15],                           # gloves, left arm, right arm
    "legs / lower body": [8, 9, 12, 16, 17, 18, 19],  # socks, pants, skirt, legs, shoes
    "background": [0],
}
REGION_ORDER = ["head", "torso / shirt", "arms", "legs / lower body", "background"]


def progress(iterable, **kw):
    """tqdm progress bar if it's installed, otherwise a plain loop."""
    try:
        from tqdm.auto import tqdm
        return tqdm(iterable, **kw)
    except ImportError:
        return iterable


# ======================================================================================
# DATA: Find the images on disk and build one table with a row per image.
# ======================================================================================
def load_bgr(path):
    """Read an image as a BGR array (works with OneDrive / non-ASCII Windows paths)."""
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Could not read image: {path}")
    return img


def _images_in(folder):
    return sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)


def find_viton_dir(data_dir, max_depth=3):
    """Return the folder that contains VITON-HD's train/ and/or test/ folders."""
    root = Path(data_dir)
    level = [root]
    for _ in range(max_depth + 1):
        nxt = []
        for d in level:
            if (d / "test" / "image").is_dir() or (d / "train" / "image").is_dir():
                return d
            try:
                nxt += [c for c in d.iterdir() if c.is_dir()]
            except (PermissionError, FileNotFoundError):
                pass
        level = nxt
    return None


def _sample(items, n, seed):
    """Random sample of n items (all of them if n is None or too big), in a stable order."""
    items = list(items)
    if not n or n >= len(items):
        return items
    idx = np.random.default_rng(seed).choice(len(items), size=n, replace=False)
    return [items[i] for i in sorted(idx)]


def catalog_inria(data_dir, n=None, seed=0):
    """Pick n random INRIA-Person images, export them from Hugging Face to
    <data_dir>/inria_person (only once), and list them."""
    export_dir = Path(data_dir) / "inria_person"
    export_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    try:
        from datasets import load_dataset
        dsd = load_dataset(INRIA_HF_NAME)
        everything = [(split, i) for split, ds in dsd.items() for i in range(len(ds))]
        print(f"  INRIA: {len(everything)} images on Hugging Face, columns {list(next(iter(dsd.values())).features)}")
        for split, i in _sample(everything, n, seed):
            path = export_dir / f"inria_{split}_{i:05d}.jpg"
            if not path.exists():
                item = dsd[split][i]
                img = item.get("image") if item.get("image") is not None else item.get("img")
                if img is None:
                    continue
                img.convert("RGB").save(path, quality=95)
            rows.append(path)
    except Exception as e:  # no internet / no `datasets` package: use what's already exported
        print(f"  Could not load INRIA from Hugging Face ({e}).\n  Using images already in {export_dir}")
        rows = _sample(_images_in(export_dir), n, seed)
    return pd.DataFrame({
        "image_id": [p.stem for p in rows],
        "dataset": "INRIA-Person",
        "group": GROUP_INRIA,
        "split": [p.stem.split("_")[1] if p.stem.count("_") >= 2 else "" for p in rows],
        "file_path": [str(p) for p in rows],
        "has_person": 1,      # the INRIA images used here are the positive (person) images
        "parse_path": "",
    })


def catalog_viton(viton_dir, n=None, seed=0):
    """Pick n random VITON-HD person photos (image/) and n random garment-only photos (cloth/)."""
    rows = []
    for folder, has_person, group in (("image", 1, GROUP_VITON), ("cloth", 0, GROUP_CLOTH)):
        files = [(split, p) for split in ("test", "train")
                 if (Path(viton_dir) / split / folder).is_dir()
                 for p in _images_in(Path(viton_dir) / split / folder)]
        for split, p in _sample(files, n, seed):
            parse = Path(viton_dir) / split / "image-parse-v3" / f"{p.stem}.png"
            rows.append(dict(
                image_id=f"viton_{split}_{folder}_{p.stem}", dataset="VITON-HD", group=group,
                split=split, file_path=str(p), has_person=has_person,
                parse_path=str(parse) if (has_person and parse.exists()) else ""))
    return pd.DataFrame(rows)


def build_catalog(data_dir, per_group=None, seed=0):
    """per_group random images from each of: INRIA people, VITON-HD people, VITON-HD clothing."""
    print(f"[1] Finding images ({per_group or 'all'} random per group)")
    inria = catalog_inria(data_dir, per_group, seed)
    viton_dir = find_viton_dir(data_dir)
    if viton_dir is None:
        print(f"  WARNING: no VITON-HD folder (with test/image or train/image) found under {data_dir}")
        viton = pd.DataFrame()
    else:
        print(f"  VITON-HD folder: {viton_dir}")
        viton = catalog_viton(viton_dir, per_group, seed)
    df = pd.concat([inria, viton], ignore_index=True)
    if df.empty:
        raise SystemExit(f"No images found under {data_dir}. Check DEFAULT_DATA_DIR in py.")
    for g, n in df.group.value_counts().items():
        print(f"  {g}: {n} images")
    return df


# ======================================================================================
# ATTRIBUTES: Simple, interpretable measurements of an image and of the detected person in it.
# ======================================================================================
def colorfulness(img_bgr):
    """Hasler & Suesstrunk (2003) colourfulness metric."""
    b, g, r = cv2.split(img_bgr.astype(np.float32))
    rg, yb = np.abs(r - g), np.abs(0.5 * (r + g) - b)
    return float(np.sqrt(rg.var() + yb.var()) + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2))


def compute_attributes(img_bgr, box):
    """box = [x1, y1, x2, y2] of YOLO's best person box, or None."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    H, W = gray.shape
    a = dict(
        img_w=W, img_h=H,
        brightness=float(gray.mean()),
        contrast=float(gray.std()),
        sharpness_log=float(np.log1p(cv2.Laplacian(gray, cv2.CV_32F).var())),
        colorfulness=colorfulness(img_bgr),
        person_height_px=np.nan, person_area_frac=np.nan,
        person_bg_contrast=np.nan, truncated=np.nan,
    )
    if box is None:
        return a
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
    if x2 - x1 < 2 or y2 - y1 < 2:
        return a
    inside = gray[y1:y2, x1:x2]
    outside = np.ones_like(gray, dtype=bool)
    outside[y1:y2, x1:x2] = False
    out_mean = gray[outside].mean() if outside.any() else inside.mean()
    a.update(
        person_height_px=(y2 - y1) * IMGSZ / max(H, W),
        person_area_frac=(x2 - x1) * (y2 - y1) / (H * W),
        person_bg_contrast=float(abs(inside.mean() - out_mean)),
        truncated=float(x1 <= 2 or y1 <= 2 or x2 >= W - 2 or y2 >= H - 2),
    )
    return a


# ======================================================================================
# DETECTOR: YOLO person detection. Every other file asks YOLO for scores through PersonDetector.
# ======================================================================================
@dataclass
class Detection:
    conf: float          # highest person confidence in the image (0 if no box at all)
    box: list = None     # [x1, y1, x2, y2] of that box
    n_persons: int = 0   # number of person boxes at or above DETECT_THRESHOLD


class PersonDetector:
    def __init__(self, weights=YOLO_WEIGHTS, device=None, batch=16):
        from ultralytics import YOLO
        import torch
        self.device = device or (0 if torch.cuda.is_available() else "cpu")
        self.model = YOLO(weights)
        self.batch = batch
        print(f"  YOLO weights: {weights}  (device: {self.device})")

    def score(self, images):
        """images: list of BGR uint8 arrays -> list of Detection."""
        out = []
        for s in range(0, len(images), self.batch):
            results = self.model.predict(images[s:s + self.batch], conf=MIN_CONF, classes=[0],
                                         imgsz=IMGSZ, device=self.device, verbose=False)
            for r in results:
                if r.boxes is None or len(r.boxes) == 0:
                    out.append(Detection(0.0))
                    continue
                conf = r.boxes.conf.cpu().numpy()
                xyxy = r.boxes.xyxy.cpu().numpy()
                i = int(conf.argmax())
                out.append(Detection(float(conf[i]), xyxy[i].tolist(),
                                     int((conf >= DETECT_THRESHOLD).sum())))
        return out

    def conf(self, images):
        return np.array([d.conf for d in self.score(images)], dtype=np.float32)


def detect_and_measure(df, detector, batch=16):
    """Run YOLO on every image and measure its properties. Adds columns to df."""
    print("[2] Running YOLO and measuring image properties")
    rows, keep = [], []
    for s in progress(range(0, len(df), batch), desc="YOLO"):
        sub = df.iloc[s:s + batch]
        imgs, idx = [], []
        for i, path in zip(sub.index, sub.file_path):
            try:
                imgs.append(load_bgr(path))
                idx.append(i)
            except ValueError as e:
                print(f"  skipping unreadable file: {e}")
        for i, img, d in zip(idx, imgs, detector.score(imgs)):
            row = dict(person_conf=d.conf, n_persons=d.n_persons)
            b = d.box or [np.nan] * 4
            row.update(box_x1=b[0], box_y1=b[1], box_x2=b[2], box_y2=b[3])
            row.update(compute_attributes(img, d.box))
            rows.append(row)
            keep.append(i)
    out = pd.concat([df.loc[keep].reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    out["detected"] = out.person_conf >= DETECT_THRESHOLD
    for g, sub in out.groupby("group"):
        print(f"  {g}: detected in {sub.detected.mean():.1%} (mean confidence {sub.person_conf.mean():.2f})")
    return out


def row_box(r):
    """The stored best box of a results row, or None."""
    if pd.isna(r.box_x1):
        return None
    return [r.box_x1, r.box_y1, r.box_x2, r.box_y2]


# ======================================================================================
# EMBEDDINGS: DINOv2 image features, KMeans grouping of similar images, and a 2-D map (UMAP / t-SNE).
# ======================================================================================
def compute_embeddings(paths, device=None, batch=32):
    import torch
    from transformers import AutoImageProcessor, AutoModel
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    proc = AutoImageProcessor.from_pretrained(DINO_MODEL)
    model = AutoModel.from_pretrained(DINO_MODEL).to(device).eval()
    out = []
    for s in progress(range(0, len(paths), batch), desc="DINOv2"):
        imgs = [Image.open(p).convert("RGB") for p in paths[s:s + batch]]
        inputs = proc(images=imgs, return_tensors="pt").to(device)
        with torch.no_grad():
            out.append(model(**inputs).last_hidden_state[:, 0].cpu().numpy())  # CLS token
    emb = np.concatenate(out).astype(np.float32)
    return emb / np.linalg.norm(emb, axis=1, keepdims=True)


def choose_k(emb, k_min=3, k_max=MAX_CLUSTERS, seed=0):
    """Pick the number of clusters with the best silhouette score."""
    scores = {}
    for k in range(k_min, min(k_max, len(emb) - 1) + 1):
        labels = KMeans(k, n_init=10, random_state=seed).fit_predict(emb)
        scores[k] = float(silhouette_score(emb, labels, metric="cosine",
                                           sample_size=min(3000, len(emb)), random_state=seed))
    best = max(scores, key=scores.get)
    print("  silhouette by k: " + ", ".join(f"{k}={v:.3f}" for k, v in scores.items()) + f"  -> k={best}")
    return best


def cluster(emb, k=None, seed=0):
    k = min(k or choose_k(emb, seed=seed), MAX_CLUSTERS)
    return KMeans(k, n_init=10, random_state=seed).fit_predict(emb)


def project_2d(emb, seed=0):
    try:
        import umap
        return umap.UMAP(n_neighbors=15, min_dist=0.1, metric="cosine",
                         random_state=seed).fit_transform(emb), "UMAP"
    except ImportError:
        from sklearn.manifold import TSNE
        perp = max(5, min(30, len(emb) // 4))
        return TSNE(metric="cosine", init="pca", perplexity=perp,
                    random_state=seed).fit_transform(emb), "t-SNE"


# ======================================================================================
# MASKING: Region masking: cover part of the image, re-run YOLO, measure how much confidence drops.
# ======================================================================================
FILLS = ("grey", "blur")
MIN_REGION_FRAC = 0.005   # ignore regions smaller than 0.5% of the image
MAX_CONTROL_FRAC = 0.5    # no random control for regions covering more than half the image


# ---- where the regions are ----------------------------------------------------------
def viton_part_masks(parse_path, shape):
    """Exact body-part masks from VITON-HD's segmentation map."""
    im = Image.open(parse_path)
    if im.mode not in ("P", "L"):
        print(f"  WARNING: {parse_path} is not a label map (mode {im.mode}); skipping")
        return {}
    lab = np.array(im)
    if lab.shape != tuple(shape):
        lab = cv2.resize(lab, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    return {name: np.isin(lab, ids) for name, ids in VITON_PARTS.items()}


def box_part_masks(box, shape):
    """Approximate regions for INRIA from YOLO's person box: head = top 18% of the box,
    torso = 18-55%, legs = 55-100%, background = everything outside the box.
    (INRIA has no part labels, and arms can't be separated this way.)"""
    H, W = shape
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
    h = y2 - y1
    cuts = [y1, y1 + round(0.18 * h), y1 + round(0.55 * h), y2]
    masks = {}
    for name, (a, b) in zip(["head", "torso / shirt", "legs / lower body"], zip(cuts[:-1], cuts[1:])):
        m = np.zeros(shape, bool)
        m[a:b, x1:x2] = True
        masks[name] = m
    bg = np.ones(shape, bool)
    bg[y1:y2, x1:x2] = False
    masks["background"] = bg
    return masks


def random_rect_mask(area_frac, shape, rng):
    """Control: a rectangle with the same area, shaped like the image, at a random spot."""
    if area_frac > MAX_CONTROL_FRAC:
        return None
    H, W = shape
    s = math.sqrt(area_frac)
    h, w = max(1, round(H * s)), max(1, round(W * s))
    y, x = rng.integers(0, H - h + 1), rng.integers(0, W - w + 1)
    m = np.zeros(shape, bool)
    m[y:y + h, x:x + w] = True
    return m


# ---- covering ------------------------------------------------------------------------
def blurred_copy(img):
    return cv2.GaussianBlur(img, (0, 0), sigmaX=max(img.shape[:2]) / 30)


def apply_fill(img, mask, fill, blurred):
    out = img.copy()
    out[mask] = 128 if fill == "grey" else blurred[mask]
    return out


def run_region_masking(df, detector, n_per_dataset=60, seed=0):
    """Only images that contain a person and that YOLO detected unmasked are used."""
    print("[4] Region masking experiment")
    rng = np.random.default_rng(seed)
    cand = df[(df.has_person == 1) & df.detected]
    rows = []
    for ds_name, sub in cand.groupby("dataset"):
        if ds_name == "VITON-HD":
            sub = sub[sub.parse_path != ""]
            if sub.empty:
                print("  No VITON-HD segmentation maps (image-parse-v3) found; skipping VITON-HD masking")
                continue
        pick = sub.sample(min(n_per_dataset, len(sub)), random_state=seed)
        for _, r in progress(list(pick.iterrows()), desc=f"Masking {ds_name}"):
            img = load_bgr(r.file_path)
            shape = img.shape[:2]
            masks = viton_part_masks(r.parse_path, shape) if r.parse_path else box_part_masks(row_box(r), shape)
            blurred = blurred_copy(img)
            variants, meta = [], []
            for region, m in masks.items():
                area = float(m.mean())
                if area < MIN_REGION_FRAC:
                    continue
                ctrl = random_rect_mask(area, shape, rng)
                for fill in FILLS:
                    variants.append(apply_fill(img, m, fill, blurred))
                    meta.append((region, fill, area, "region"))
                    if ctrl is not None:
                        variants.append(apply_fill(img, ctrl, fill, blurred))
                        meta.append((region, fill, area, "random control"))
            if not variants:
                continue
            for (region, fill, area, kind), c in zip(meta, detector.conf(variants)):
                rows.append(dict(image_id=r.image_id, dataset=ds_name, region=region, fill=fill,
                                 kind=kind, area_frac=area, base_conf=r.person_conf,
                                 conf_after=float(c), drop=float(r.person_conf - c),
                                 still_detected=bool(c >= DETECT_THRESHOLD)))
    res = pd.DataFrame(rows)
    if not res.empty:
        summary = (res[res.kind == "region"].groupby(["dataset", "region"])
                   .agg(mean_drop=("drop", "mean"), still_detected=("still_detected", "mean")))
        print(summary.round(3).to_string())
    return res


# ---- sliding-patch heatmap -------------------------------------------------------------
def occlusion_map(img, detector, grid=10):
    """Grey patch (2/grid of the image) slid in steps of 1/grid. Returns (base_conf, heat),
    where heat[y, x] = average confidence drop when that pixel was covered."""
    H, W = img.shape[:2]
    ph, pw = math.ceil(2 * H / grid), math.ceil(2 * W / grid)
    spots = [(round(i * H / grid), round(j * W / grid)) for i in range(grid - 1) for j in range(grid - 1)]
    variants = []
    for y, x in spots:
        im = img.copy()
        im[y:y + ph, x:x + pw] = 128
        variants.append(im)
    base = float(detector.conf([img])[0])
    heat, cnt = np.zeros((H, W), np.float32), np.zeros((H, W), np.float32)
    for (y, x), c in zip(spots, detector.conf(variants)):
        heat[y:y + ph, x:x + pw] += base - c
        cnt[y:y + ph, x:x + pw] += 1
    return base, heat / np.maximum(cnt, 1)


# ======================================================================================
# SENSITIVITY: Sensitivity curves: change ONE thing step by step and record when YOLO stops detecting.
# ======================================================================================
SWEEPS = {
    "size": [1.0, 0.7, 0.5, 0.35, 0.25, 0.18, 0.12, 0.08],
    "brightness": [2.0, 1.5, 1.0, 0.7, 0.5, 0.3, 0.2, 0.1, 0.05],
    "blur": [0, 1, 2, 4, 8, 16],
}


def shrink(img, s):
    H, W = img.shape[:2]
    small = cv2.resize(img, (max(1, round(W * s)), max(1, round(H * s))), interpolation=cv2.INTER_AREA)
    canvas = np.full_like(img, 128)
    y, x = (H - small.shape[0]) // 2, (W - small.shape[1]) // 2
    canvas[y:y + small.shape[0], x:x + small.shape[1]] = small
    return canvas


def change_brightness(img, f):
    return np.clip(img.astype(np.float32) * f, 0, 255).astype(np.uint8)


def blur(img, sigma_yolo_px):
    if sigma_yolo_px == 0:
        return img
    sigma = sigma_yolo_px * max(img.shape[:2]) / IMGSZ
    return cv2.GaussianBlur(img, (0, 0), sigmaX=sigma)


TRANSFORMS = {"size": shrink, "brightness": change_brightness, "blur": blur}


def run_sensitivity(df, detector, n_per_dataset=60, seed=0):
    """Only images that contain a person and that YOLO detected unchanged are used."""
    print("[5] Sensitivity curves (size, brightness, blur)")
    cand = df[(df.has_person == 1) & df.detected]
    rows = []
    for ds_name, sub in cand.groupby("dataset"):
        pick = sub.sample(min(n_per_dataset, len(sub)), random_state=seed)
        for _, r in progress(list(pick.iterrows()), desc=f"Sweeps {ds_name}"):
            img = load_bgr(r.file_path)
            variants, meta = [], []
            for sweep, levels in SWEEPS.items():
                for lv in levels:
                    variants.append(TRANSFORMS[sweep](img, lv))
                    meta.append((sweep, lv))
            for (sweep, lv), c in zip(meta, detector.conf(variants)):
                h = r.person_height_px * (lv if sweep == "size" else 1.0)
                rows.append(dict(image_id=r.image_id, dataset=ds_name, sweep=sweep, level=lv,
                                 person_height_px=h, conf=float(c),
                                 detected=bool(c >= DETECT_THRESHOLD)))
    res = pd.DataFrame(rows)
    if not res.empty:
        print(res.groupby(["sweep", "dataset", "level"]).detected.mean().unstack(1).round(2).to_string())
    return res


# ======================================================================================
# PLOTS: Every figure the pipeline makes. Each function saves one PNG into <out>/figures/.
# ======================================================================================
CONTROL_COLOR = "#9a9a94"
plt.rcParams.update({
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": "#e6e6e3", "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.titleweight": "bold", "axes.titlesize": 11, "font.size": 9,
})


def _save(fig, out, name):
    d = Path(out) / "figures"
    d.mkdir(parents=True, exist_ok=True)
    fig.savefig(d / name, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved figures/{name}")


def _thumb(path, height=150):
    img = cv2.cvtColor(load_bgr(path), cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]
    return cv2.resize(img, (max(1, round(w * height / h)), height), interpolation=cv2.INTER_AREA)


def _rate_ci(x):
    """Mean of a 0/1 series with a 95% normal-approximation interval."""
    x = pd.Series(x).astype(float).dropna()
    n = len(x)
    if n == 0:
        return np.nan, np.nan, np.nan
    p = x.mean()
    half = 1.96 * np.sqrt(p * (1 - p) / n)
    return p, max(0, p - half), min(1, p + half)


def _mean_ci(x):
    x = pd.Series(x).astype(float).dropna()
    if len(x) == 0:
        return np.nan, 0.0
    return x.mean(), (1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0)


def _groups(df):
    return [g for g in GROUP_ORDER if g in set(df.group)]


# ---- 1. baseline: how often does YOLO fire on each group? ----------------------------
def fig_confidence_by_group(df, out):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw=dict(width_ratios=[1.6, 1]))
    bins = np.linspace(0, 1, 41)
    for g in _groups(df):
        a1.hist(df.loc[df.group == g, "person_conf"], bins=bins, histtype="step", lw=2,
                color=GROUP_COLORS[g], label=g)
    a1.axvline(DETECT_THRESHOLD, color="k", ls="--", lw=1)
    a1.text(DETECT_THRESHOLD + 0.01, a1.get_ylim()[1] * 0.92,
            f"cutoff {DETECT_THRESHOLD}", fontsize=8)
    a1.set(title="YOLO's highest person confidence per image", xlabel="person confidence",
           ylabel="number of images")
    a1.legend(frameon=False)

    groups = _groups(df)
    stats = [_rate_ci(df.loc[df.group == g, "detected"]) for g in groups]
    for i, (g, (p, lo, hi)) in enumerate(zip(groups, stats)):
        a2.bar(i, p, color=GROUP_COLORS[g], width=0.6)
        a2.errorbar(i, p, yerr=[[p - lo], [hi - p]], color="k", capsize=4, lw=1)
        a2.text(i, hi + 0.02, f"{p:.0%}", ha="center", fontsize=9)
    a2.set_xticks(range(len(groups)), [g.replace(" ", "\n", 1) for g in groups])
    a2.set(ylim=(0, 1.1), title="Share of images with a person detected",
           ylabel=f"share with confidence ≥ {DETECT_THRESHOLD}")
    fig.text(0.62, -0.04, "For clothing-only images every detection is a false alarm.", fontsize=8)
    _save(fig, out, "fig01_confidence_by_group.png")


def fig_roc_pr(df, out):
    y, s = df.has_person.values, df.person_conf.values
    if len(np.unique(y)) < 2:
        print("  skipping ROC/PR: needs both person and clothing-only images")
        return
    fpr, tpr, _ = roc_curve(y, s)
    prec, rec, _ = precision_recall_curve(y, s)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
    a1.plot(fpr, tpr, lw=2, color=CLUSTER_COLORS[0])
    a1.plot([0, 1], [0, 1], ":", color=CONTROL_COLOR)
    a1.set(title=f"ROC: people vs clothing-only (AUC {auc(fpr, tpr):.3f})",
           xlabel="false positive rate", ylabel="true positive rate")
    a2.plot(rec, prec, lw=2, color=CLUSTER_COLORS[0])
    a2.set(title=f"Precision-recall (AP {average_precision_score(y, s):.3f})",
           xlabel="recall", ylabel="precision", ylim=(0, 1.02))
    _save(fig, out, "fig02_roc_pr.png")


# ---- 2. how similar are the images (DINOv2 groups) ----------------------------------
def fig_similarity_map(df, method, out):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    for g in _groups(df):
        m = df.group == g
        axes[0].scatter(df.map_x[m], df.map_y[m], s=6, color=GROUP_COLORS[g], label=g)
    axes[0].legend(frameon=False, markerscale=2)
    axes[0].set_title("Coloured by image group")
    for c in sorted(df.cluster.unique()):
        m = df.cluster == c
        axes[1].scatter(df.map_x[m], df.map_y[m], s=6, color=CLUSTER_COLORS[c], label=f"cluster {c}")
    axes[1].legend(frameon=False, markerscale=2, fontsize=7)
    axes[1].set_title("Coloured by cluster")
    sc = axes[2].scatter(df.map_x, df.map_y, s=6, c=df.person_conf, cmap="Blues", vmin=0, vmax=1,
                         edgecolors="#bdbdb8", linewidths=0.2)
    fig.colorbar(sc, ax=axes[2], label="YOLO person confidence")
    axes[2].set_title("Coloured by YOLO confidence")
    for ax in axes:
        ax.set_xticks([]), ax.set_yticks([]), ax.grid(False)
    fig.suptitle(f"{method} map of DINOv2 features: nearby dots = similar-looking images "
                 "(distances between groups are not meaningful)", y=1.0)
    _save(fig, out, "fig03_similarity_map.png")


def fig_clusters(df, out):
    clusters = sorted(df.cluster.unique())
    comp = pd.crosstab(df.cluster, df.group, normalize="index").reindex(columns=_groups(df), fill_value=0)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.2))
    bottom = np.zeros(len(comp))
    for g in comp.columns:
        a1.bar(comp.index, comp[g], bottom=bottom, color=GROUP_COLORS[g], label=g,
               edgecolor="white", linewidth=2)
        bottom += comp[g].values
    a1.set(title="What each cluster is made of", xlabel="cluster", ylabel="share of the cluster's images")
    a1.set_xticks(clusters)
    a1.legend(frameon=False, fontsize=8, loc="upper right")

    ppl = df[df.has_person == 1]
    for c in clusters:
        sub = ppl[ppl.cluster == c]
        if sub.empty:
            continue
        p, lo, hi = _rate_ci(sub.detected)
        a2.bar(c, p, color=CLUSTER_COLORS[c], width=0.6)
        a2.errorbar(c, p, yerr=[[p - lo], [hi - p]], color="k", capsize=3, lw=1)
        a2.text(c, hi + 0.02, f"n={len(sub)}", ha="center", fontsize=7)
    a2.set(title="Detection rate for person images in each cluster", xlabel="cluster",
           ylabel="share detected", ylim=(0, 1.12))
    a2.set_xticks(clusters)
    _save(fig, out, "fig04_clusters.png")


def fig_cluster_examples(df, out, per_cluster=6, seed=0):
    clusters = sorted(df.cluster.unique())
    fig, axes = plt.subplots(len(clusters), per_cluster, figsize=(1.9 * per_cluster, 2.1 * len(clusters)),
                             squeeze=False)
    for r, c in enumerate(clusters):
        sub = df[df.cluster == c]
        sub = sub.sample(min(per_cluster, len(sub)), random_state=seed)
        for k in range(per_cluster):
            ax = axes[r, k]
            ax.axis("off")
            if k < len(sub):
                row = sub.iloc[k]
                ax.imshow(_thumb(row.file_path))
                ax.set_title(f"{row.dataset.split('-')[0]}  conf {row.person_conf:.2f}", fontsize=7)
        axes[r, 0].text(-0.08, 0.5, f"cluster {c}\n(n={len(df[df.cluster == c])})", transform=axes[r, 0].transAxes,
                        ha="right", va="center", fontsize=9, fontweight="bold")
    fig.suptitle("Random examples from each cluster: look for what they share", y=1.0)
    _save(fig, out, "fig05_cluster_examples.png")


# ---- 3. what does YOLO depend on? -----------------------------------------------------
def fig_occlusion_examples(examples, out):
    """examples: list of (rgb_image, heat, title)."""
    if not examples:
        return
    n = len(examples)
    fig, axes = plt.subplots(2, n, figsize=(2.6 * n, 6.5), squeeze=False)
    vmax = max(float(np.nanmax(h)) for _, h, _ in examples) or 1.0
    for k, (img, heat, title) in enumerate(examples):
        axes[0, k].imshow(img)
        axes[0, k].set_title(title, fontsize=8)
        axes[1, k].imshow(img)
        im = axes[1, k].imshow(np.clip(heat, 0, None), cmap="Reds", alpha=0.6, vmin=0, vmax=vmax)
    for ax in axes.ravel():
        ax.axis("off")
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.6, label="confidence drop when covered")
    fig.suptitle("Sliding grey patch: darker red = covering this area lowers YOLO's confidence more")
    _save(fig, out, "fig06_occlusion_examples.png")


def _masking_panels(res, out, value, ylabel, title, name):
    if res.empty:
        return
    datasets = [d for d in ["INRIA-Person", "VITON-HD"] if d in set(res.dataset)]
    fills = list(dict.fromkeys(res.fill))
    fig, axes = plt.subplots(len(fills), len(datasets), figsize=(6.5 * len(datasets), 3.6 * len(fills)),
                             squeeze=False, sharey=True)
    for i, fill in enumerate(fills):
        for j, ds in enumerate(datasets):
            ax = axes[i, j]
            sub = res[(res.dataset == ds) & (res.fill == fill)]
            regions = [r for r in REGION_ORDER if r in set(sub.region)]
            for k, reg in enumerate(regions):
                for off, kind, color in ((-0.2, "region", DATASET_COLORS[ds]),
                                         (0.2, "random control", CONTROL_COLOR)):
                    vals = sub[(sub.region == reg) & (sub.kind == kind)][value]
                    if vals.empty:
                        continue
                    if value == "still_detected":
                        m, lo, hi = _rate_ci(vals)
                        err = [[m - lo], [hi - m]]
                    else:
                        m, half = _mean_ci(vals)
                        err = half
                    ax.bar(k + off, m, width=0.38, color=color,
                           label=("covered region" if kind == "region" else "same-size patch at random spot")
                           if k == 0 else None)
                    ax.errorbar(k + off, m, yerr=err, color="k", capsize=3, lw=1)
            areas = [sub[(sub.region == r) & (sub.kind == "region")].area_frac.mean() for r in regions]
            ax.set_xticks(range(len(regions)),
                          [f"{r.replace(' / ', '/')}\n({a:.0%} of image)" for r, a in zip(regions, areas)],
                          fontsize=8)
            ax.set_title(f"{ds} — {fill} fill")
            if j == 0:
                ax.set_ylabel(ylabel)
            ax.axhline(0, color="k", lw=0.8)
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    _save(fig, out, name)


def fig_region_masking(res, out):
    _masking_panels(res, out, "drop", "mean confidence drop",
                    "Covering each region: how much YOLO's confidence falls (error bars = 95% interval)",
                    "fig07_region_masking_drop.png")
    _masking_panels(res, out, "still_detected", "share still detected",
                    f"Covering each region: share of people still detected (confidence ≥ {DETECT_THRESHOLD})",
                    "fig08_region_masking_detection.png")


def fig_sensitivity(res, out):
    if res.empty:
        return
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.4), sharey=True)
    xlabels = {"size": "person height as YOLO sees it (pixels, median per step)",
               "brightness": "brightness factor (1 = original)",
               "blur": "blur radius (pixels as YOLO sees it)"}
    for ax, sweep in zip(axes, ["size", "brightness", "blur"]):
        for ds in [d for d in ["INRIA-Person", "VITON-HD"] if d in set(res.dataset)]:
            sub = res[(res.sweep == sweep) & (res.dataset == ds)]
            pts = []
            for lv, g in sub.groupby("level"):
                p, lo, hi = _rate_ci(g.detected)
                x = g.person_height_px.median() if sweep == "size" else lv
                pts.append((x, p, lo, hi))
            pts.sort()
            x, p, lo, hi = map(np.array, zip(*pts))
            c = DATASET_COLORS[ds]
            ax.plot(x, p, "o-", color=c, lw=2, ms=6, label=f"{ds} (n={sub.image_id.nunique()})")
            ax.fill_between(x, lo, hi, color=c, alpha=0.15, lw=0)
        ax.set_xscale("log" if sweep != "blur" else "symlog", **({"linthresh": 1} if sweep == "blur" else {}))
        ax.set(xlabel=xlabels[sweep], title=f"Changing {sweep} only", ylim=(-0.02, 1.05))
        if sweep == "brightness":
            ax.axvline(1, color=CONTROL_COLOR, ls=":", lw=1)
    axes[0].set_ylabel(f"share detected (conf ≥ {DETECT_THRESHOLD})")
    axes[0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle("Where YOLO breaks: detection rate as one property is changed (band = 95% interval)")
    _save(fig, out, "fig09_sensitivity_curves.png")


# ---- 4. which real-photo properties go with misses? ---------------------------------
def attribute_correlations(df):
    ppl = df[df.has_person == 1]
    rows = {}
    for ds, sub in ppl.groupby("dataset"):
        rows[ds] = {a: sub[a].corr(sub.person_conf, method="spearman") for a in ATTRS}
    return pd.DataFrame(rows)


def fig_attribute_correlations(corr, out):
    fig, ax = plt.subplots(figsize=(9, 4.8))
    datasets = [d for d in ["INRIA-Person", "VITON-HD"] if d in corr.columns]
    y = np.arange(len(corr))
    h = 0.8 / len(datasets)
    for k, ds in enumerate(datasets):
        ax.barh(y + (k - (len(datasets) - 1) / 2) * h, corr[ds].values, height=h * 0.9,
                color=DATASET_COLORS[ds], label=ds)
    ax.set_yticks(y, [ATTR_LABELS[a] for a in corr.index])
    ax.axvline(0, color="k", lw=0.8)
    ax.set(xlim=(-1, 1), xlabel="Spearman ρ with YOLO confidence (people images only)",
           title="Which properties go along with higher / lower confidence")
    ax.legend(frameon=False)
    _save(fig, out, "fig10_attribute_correlations.png")


def fig_attribute_curves(df, out, n_bins=5):
    ppl = df[df.has_person == 1]
    cols = 4
    rows = int(np.ceil(len(ATTRS) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.3 * cols, 3.3 * rows), sharey=True, squeeze=False)
    for ax, a in zip(axes.ravel(), ATTRS):
        for ds, sub in ppl.groupby("dataset"):
            sub = sub.dropna(subset=[a])
            if sub[a].nunique() < 2:
                continue
            if a == "truncated":
                bins = sub[a]
            else:
                bins = pd.qcut(sub[a].rank(method="first"), min(n_bins, len(sub)), labels=False)
            pts = []
            for _, g in sub.groupby(bins):
                p, lo, hi = _rate_ci(g.detected)
                pts.append((g[a].median(), p, lo, hi))
            x, p, lo, hi = map(np.array, zip(*sorted(pts)))
            c = DATASET_COLORS[ds]
            ax.plot(x, p, "o-", color=c, lw=2, ms=6, label=ds)
            ax.fill_between(x, lo, hi, color=c, alpha=0.15, lw=0)
        ax.set(title=ATTR_LABELS[a], xlabel="median of each equal-sized group", ylim=(-0.02, 1.05))
    for ax in axes.ravel()[len(ATTRS):]:
        ax.axis("off")
    for ax in axes[:, 0]:
        ax.set_ylabel("share detected")
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle(f"Detection rate across {n_bins} equal-sized groups of each property (people images only)")
    fig.tight_layout()
    _save(fig, out, "fig11_attribute_curves.png")


def fig_hard_easy(df, out, per_row=6):
    ppl = df[df.has_person == 1]
    rows = []
    for ds, sub in ppl.groupby("dataset"):
        rows.append((f"{ds}\nlowest confidence", sub.nsmallest(per_row, "person_conf")))
    cloth = df[df.group == GROUP_CLOTH]
    if not cloth.empty:
        rows.append(("clothing only\nhighest confidence\n(false alarms)", cloth.nlargest(per_row, "person_conf")))
    rows.append(("people\nhighest confidence", ppl.nlargest(per_row, "person_conf")))
    fig, axes = plt.subplots(len(rows), per_row, figsize=(1.9 * per_row, 2.3 * len(rows)), squeeze=False)
    for r, (label, sub) in enumerate(rows):
        for k in range(per_row):
            ax = axes[r, k]
            ax.axis("off")
            if k < len(sub):
                row = sub.iloc[k]
                ax.imshow(_thumb(row.file_path))
                ax.set_title(f"conf {row.person_conf:.2f}", fontsize=7)
        axes[r, 0].text(-0.08, 0.5, label, transform=axes[r, 0].transAxes, ha="right", va="center",
                        fontsize=8, fontweight="bold")
    fig.suptitle("Hardest, false-alarm and easiest images")
    _save(fig, out, "fig12_hard_easy_examples.png")


# ======================================================================================
# RUN_ANALYSIS: Main pipeline
# ======================================================================================
def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    p.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    p.add_argument("--per-group", type=int, default=100,
                   help="random images from EACH group (INRIA people, VITON people, VITON clothing); 0 = all")
    p.add_argument("--yolo-weights", default=YOLO_WEIGHTS)
    p.add_argument("--k", type=int, default=None, help=f"number of clusters (default: best silhouette, max {MAX_CLUSTERS})")
    p.add_argument("--masking-n", type=int, default=30, help="images per dataset for region masking")
    p.add_argument("--sensitivity-n", type=int, default=30, help="images per dataset for sensitivity curves")
    p.add_argument("--occlusion-examples", type=int, default=3, help="sliding-patch heatmaps per dataset")
    p.add_argument("--skip-masking", action="store_true")
    p.add_argument("--skip-sensitivity", action="store_true")
    p.add_argument("--fresh", action="store_true", help="ignore cached YOLO results and embeddings")
    p.add_argument("--device", default=None, help="e.g. cpu, 0 (first GPU)")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def cached_detection(catalog, detector, out, fresh):
    path = out / "cache_detections.csv"
    if path.exists() and not fresh:
        cached = pd.read_csv(path, keep_default_na=False, na_values=[""])
        if sorted(cached.file_path) == sorted(catalog.file_path):
            print("[2] Loaded cached YOLO results")
            cached["parse_path"] = cached.parse_path.fillna("")
            cached["detected"] = cached.detected.astype(bool)
            return cached
    df = detect_and_measure(catalog, detector)
    df.to_csv(path, index=False)
    return df


def cached_embeddings(df, out, device, fresh):
    path = out / "cache_embeddings.npz"
    if path.exists() and not fresh:
        z = np.load(path, allow_pickle=True)
        if list(z["paths"]) == list(df.file_path):
            print("[3] Loaded cached DINOv2 embeddings")
            return z["emb"]
    print("[3] DINOv2 embeddings")
    if device is not None and str(device).isdigit():
        device = f"cuda:{device}"
    emb = compute_embeddings(list(df.file_path), device=device)
    np.savez(path, emb=emb, paths=np.array(df.file_path))
    return emb


def occlusion_examples(df, detector, n_per_dataset, seed):
    ex = []
    cand = df[(df.has_person == 1) & df.detected]
    for ds, sub in cand.groupby("dataset"):
        for _, r in sub.sample(min(n_per_dataset, len(sub)), random_state=seed).iterrows():
            img = load_bgr(r.file_path)
            base, heat = occlusion_map(img, detector)
            ex.append((cv2.cvtColor(img, cv2.COLOR_BGR2RGB), heat, f"{ds}\nconf {base:.2f}"))
    return ex


def main():
    args = parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = int(args.device) if args.device and args.device.isdigit() else args.device

    catalog = build_catalog(args.data_dir, args.per_group or None, args.seed)
    detector = PersonDetector(args.yolo_weights, device=device)
    df = cached_detection(catalog, detector, out, args.fresh)

    emb = cached_embeddings(df, out, args.device, args.fresh)
    df["cluster"] = cluster(emb, args.k, seed=args.seed)
    xy, method = project_2d(emb, seed=args.seed)
    df["map_x"], df["map_y"] = xy[:, 0], xy[:, 1]

    df.drop(columns=["map_x", "map_y"]).to_csv(out / "results.csv", index=False)
    (df.groupby("cluster")
       .agg(n_images=("image_id", "size"),
            share_inria=("dataset", lambda s: (s == "INRIA-Person").mean()),
            share_clothing_only=("group", lambda s: (s == GROUP_CLOTH).mean()),
            mean_conf=("person_conf", "mean"))
       .join(df[df.has_person == 1].groupby("cluster").detected.mean().rename("person_detection_rate"))
       .to_csv(out / "cluster_summary.csv"))

    masking = pd.DataFrame()
    if not args.skip_masking:
        masking = run_region_masking(df, detector, args.masking_n, args.seed)
        masking.to_csv(out / "region_masking.csv", index=False)
    sens = pd.DataFrame()
    if not args.skip_sensitivity:
        sens = run_sensitivity(df, detector, args.sensitivity_n, args.seed)
        sens.to_csv(out / "sensitivity.csv", index=False)

    print("[6] Figures")
    corr = attribute_correlations(df)
    corr.to_csv(out / "attribute_correlations.csv")
    fig_confidence_by_group(df, out)
    fig_roc_pr(df, out)
    fig_similarity_map(df, method, out)
    fig_clusters(df, out)
    fig_cluster_examples(df, out, seed=args.seed)
    if args.occlusion_examples > 0:
        fig_occlusion_examples(occlusion_examples(df, detector, args.occlusion_examples, args.seed), out)
    fig_region_masking(masking, out)
    fig_sensitivity(sens, out)
    fig_attribute_correlations(corr, out)
    fig_attribute_curves(df, out)
    fig_hard_easy(df, out)

    summary = {
        "yolo_weights": args.yolo_weights,
        "detect_threshold": DETECT_THRESHOLD,
        "n_images": {g: int(n) for g, n in df.group.value_counts().items()},
        "detection_rate": {g: round(float(s.detected.mean()), 4) for g, s in df.groupby("group")},
        "n_clusters": int(df.cluster.nunique()),
    }
    json.dump(summary, open(out / "summary.json", "w"), indent=2)
    print(json.dumps(summary, indent=2))
    print(f"\nDone. Results in {out}")


if __name__ == "__main__":
    main()