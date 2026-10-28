#!/usr/bin/env python3
"""
person_dataset_analysis.py

Combines INRIA-Person (Hugging Face: marcelarosalesj/inria-person) with your
local VITON-HD folder, then:

  1. Runs YOLO on every image -> probability that a person is in the image
     (= confidence of the most confident "person" detection, 0 if none).
  2. Embeds every image with DINOv2 (the self-supervised vision backbone used
     under many segmentation models) and clusters similar images with KMeans.
  3. Writes results.csv with one row per image:
        image_name, dataset, split, subfolder, person_probability,
        n_persons_detected, cluster, nn_sim_other_dataset, ...
  4. Writes figures + report.html:
        - 2D similarity map coloured by dataset / cluster / person probability
        - person-probability distributions per dataset and per cluster
        - cluster composition and representative images per cluster
        - similarity heatmaps and similarity distributions within/between datasets
        - per-image explanations: which regions drive YOLO's person score
          (occlusion sensitivity) and which drive the DINOv2 embedding (attention)
        - VITON-HD averages: mean importance maps, and importance per body part
          using VITON-HD's own image-parse-v3 segmentation labels
        - detection quality vs ground truth (person photos vs garment-only
          photos): probability histograms, ROC curves for YOLO and for
          DINOv2-feature and pixel-PCA baselines
        - eigen-images (pixel SVD/PCA): mean image, top components, singular
          value spectrum, low-rank reconstructions
        - cluster statistics (sizes, purity, ARI/NMI/homogeneity/completeness
          against dataset labels)
        - DINOv2 vs pixel-space maps, a thumbnail map, maps coloured by
          lighting / colour / sharpness / body pose
        - montages of clusters that mix datasets, missed people, false alarms,
          and hardest vs easiest images
        - attribute analysis: how lighting, contrast, colour, sharpness, image
          shape and body pose (from YOLO-pose keypoints) relate to YOLO's
          person probability (correlations, decile curves, permutation
          importance)

---------------------------------------------------------------------------
Default folders (change DEFAULT_DATA_DIR / DEFAULT_OUT_DIR below, or pass flags):
    Data (NOT pushed to GitHub):  C:\\Users\\ishmi\\OneDrive\\Desktop\\data
        - VITON-HD lives here (the folder with test/ and train/ is found
          automatically, even if it is one or two levels down)
        - INRIA-Person images are exported to data\\inria_person
        - big cache files (YOLO scores, embeddings) go to data\\cache
    Results + visualizations:     C:\\Users\\ishmi\\OneDrive\\Desktop\\CSDS395-SeniorProject\\results_YOLO

Install:
    pip install ultralytics transformers datasets scikit-learn umap-learn matplotlib pandas tqdm
    (for an NVIDIA GPU on Windows, first install the CUDA build of PyTorch from pytorch.org)

Run (from the CSDS395-SeniorProject folder) - small sample, 100 images per folder:
    python person_dataset_analysis.py

# Full run with ALL images (disabled for now; to enable, set MAX_PER_FOLDER = None below):
#   python person_dataset_analysis.py

Which VITON-HD folders are used:
    default "image,cloth" -> the person photos and the garment-only photos
    (garments make a useful "no human" contrast). Use --viton-folders all to
    include every image folder (masks, densepose, parse maps, pose renders...).
---------------------------------------------------------------------------
"""
from __future__ import annotations

import argparse
import contextlib
import html
import io
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm.auto import tqdm

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# VITON-HD image-parse-v3 label ids (LIP / CIHP 20-class convention)
PARSE_LABELS = [
    "background", "hat", "hair", "glove", "sunglasses", "upper-clothes", "dress",
    "coat", "socks", "pants", "jumpsuit", "scarf", "skirt", "face", "left-arm",
    "right-arm", "left-leg", "right-leg", "left-shoe", "right-shoe",
]
# Interpretable measurements related to how hard a person is to detect
IMAGE_ATTRS = ["brightness", "contrast", "sharpness_log", "saturation", "colorfulness",
               "light_asym_lr", "light_asym_tb", "edge_density", "aspect_ratio", "megapixels"]
POSE_ATTRS = ["kp_visible_frac", "face_visible", "shoulder_width_ratio", "body_tilt_deg"]

# ---- SAMPLE SIZE ------------------------------------------------------------
# Small-sample run: at most this many images per INRIA split and per VITON-HD
# split+folder (100 -> roughly 500 images total).
MAX_PER_FOLDER = 100
# Full run with ALL images (uncomment the line below, and comment out the one above):
# MAX_PER_FOLDER = None
# -----------------------------------------------------------------------------

DEFAULT_DATA_DIR = r"C:\Users\ishmi\OneDrive\Desktop\data"
DEFAULT_OUT_DIR = r"C:\Users\ishmi\OneDrive\Desktop\CSDS395-SeniorProject\results_YOLO"

AVG_SIZE = (192, 256)  # (W, H) canvas for averaging VITON-HD maps (3:4 like the 768x1024 originals)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ----------------------------------------------------------------------------
# Arguments
# ----------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default=DEFAULT_DATA_DIR,
                   help="Local data folder (kept out of GitHub): INRIA export and caches go here")
    p.add_argument("--viton-root", default=None,
                   help="Folder containing VITON-HD train/ and test/ (default: found inside --data-dir)")
    p.add_argument("--viton-folders", default="image,cloth",
                   help='Comma-separated subfolders of train/ and test/ to use, or "all"')
    p.add_argument("--out", default=DEFAULT_OUT_DIR, help="Results + visualizations folder")
    p.add_argument("--inria-dataset", default="marcelarosalesj/inria-person")
    p.add_argument("--inria-dir", default=None,
                   help="Use a folder of already-downloaded INRIA images instead of Hugging Face")
    p.add_argument("--skip-inria", action="store_true")
    p.add_argument("--max-per-folder", type=int, default=MAX_PER_FOLDER,
                   help="Cap images per INRIA split / VITON-HD split+folder (default: MAX_PER_FOLDER)")
    p.add_argument("--yolo-weights", default="yolo11m.pt", help="Any Ultralytics detection weights")
    p.add_argument("--pose-weights", default="yolo11m-pose.pt",
                   help="Ultralytics pose weights, used to measure body angle / visibility")
    p.add_argument("--skip-pose", action="store_true")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--embed-model", default="facebook/dinov2-base",
                   help="DINOv2 checkpoint (dinov2-small is faster, dinov2-large is stronger)")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--k", type=int, default=None, help="Number of clusters (default: chosen by silhouette)")
    p.add_argument("--k-min", type=int, default=4)
    p.add_argument("--k-max", type=int, default=15)
    p.add_argument("--examples-per-group", type=int, default=3,
                   help="Images per dataset group in the explanation figure")
    p.add_argument("--occlusion-samples", type=int, default=60,
                   help="VITON-HD person images used for the averaged importance maps")
    p.add_argument("--occ-grid", type=int, default=10,
                   help="Occlusion grid resolution (patch = 2/grid of the image, stride = 1/grid)")
    p.add_argument("--skip-explanations", action="store_true")
    p.add_argument("--device", default=None, help="cuda / mps / cpu (default: auto)")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def get_device(arg):
    if arg:
        return arg
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# ----------------------------------------------------------------------------
# 1. Collect images
# ----------------------------------------------------------------------------
def to_pil(obj) -> Image.Image:
    if isinstance(obj, Image.Image):
        return obj
    if isinstance(obj, dict):
        if obj.get("bytes"):
            return Image.open(io.BytesIO(obj["bytes"]))
        if obj.get("path"):
            return Image.open(obj["path"])
    if isinstance(obj, (bytes, bytearray)):
        return Image.open(io.BytesIO(obj))
    if isinstance(obj, str):
        return Image.open(obj)
    if isinstance(obj, np.ndarray):
        return Image.fromarray(obj)
    raise TypeError(f"Don't know how to turn {type(obj)} into an image")


def export_inria(dataset_name: str, out_dir: Path, max_n):
    """Download INRIA-Person from Hugging Face and save every image as a JPEG."""
    from datasets import load_dataset

    out_dir.mkdir(parents=True, exist_ok=True)
    ds = load_dataset(dataset_name)
    rows = []
    for split in ds.keys():
        d = ds[split]
        feats = d.features
        if "image" in d.column_names:
            img_col = "image"
        else:
            img_col = next(c for c, f in feats.items() if type(f).__name__ == "Image")
        meta_cols = [c for c in d.column_names if c != img_col]
        n = len(d) if max_n is None else min(max_n, len(d))
        for i in tqdm(range(n), desc=f"INRIA-Person {split}"):
            ex = d[i]
            fname = f"inria_{split}_{i:05d}.jpg"
            path = out_dir / fname
            if not path.exists():
                to_pil(ex[img_col]).convert("RGB").save(path, quality=95)
            row = dict(image_name=fname, dataset="INRIA-Person", split=split, subfolder="image",
                       group="INRIA-Person", path=str(path))
            # keep any simple metadata the dataset ships with (e.g. a pos/neg label)
            for c in meta_cols:
                v = ex[c]
                f = feats[c]
                if type(f).__name__ == "ClassLabel" and isinstance(v, int):
                    v = f.int2str(v)
                if v is None or isinstance(v, (str, int, float, bool)):
                    row[f"inria_{c}"] = v
            rows.append(row)
    return rows


def collect_inria_folder(folder: Path, max_n):
    files = sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMG_EXTS)
    if max_n:
        files = files[:max_n]
    return [dict(image_name=str(p.relative_to(folder)), dataset="INRIA-Person", split="",
                 subfolder="image", group="INRIA-Person", path=str(p)) for p in files]


def find_viton_root(start: Path, max_depth=2):
    """Return the folder that holds VITON-HD's train/ and/or test/ folders."""
    def is_root(d):
        return (d / "train").is_dir() or (d / "test").is_dir()

    if is_root(start):
        return start
    level = [start]
    for _ in range(max_depth):
        nxt = []
        for d in level:
            for sub in sorted(x for x in d.iterdir() if x.is_dir()):
                if sub.name.lower() in ("cache", "inria_person"):
                    continue
                if is_root(sub):
                    return sub
                nxt.append(sub)
        level = nxt
    raise SystemExit(f"Couldn't find VITON-HD (a folder containing train/ or test/) inside {start}. "
                     "Pass --viton-root explicitly.")


def collect_viton(root: Path, folders: str, max_n):
    rows = []
    for split in ("train", "test"):
        split_dir = root / split
        if not split_dir.is_dir():
            log(f"WARNING: {split_dir} not found, skipping")
            continue
        if folders.strip().lower() == "all":
            subs = sorted(d.name for d in split_dir.iterdir() if d.is_dir())
        else:
            subs = [s.strip() for s in folders.split(",") if s.strip()]
        for sub in subs:
            d = split_dir / sub
            if not d.is_dir():
                log(f"WARNING: {d} not found, skipping")
                continue
            files = sorted(p for p in d.iterdir() if p.suffix.lower() in IMG_EXTS)
            if not files:
                continue
            if max_n:
                files = files[:max_n]
            for p in files:
                rows.append(dict(image_name=f"{split}/{sub}/{p.name}", dataset="VITON-HD", split=split,
                                 subfolder=sub, group=f"VITON-HD/{sub}", path=str(p)))
    return rows


# ----------------------------------------------------------------------------
# 2. YOLO person probability
# ----------------------------------------------------------------------------
def _parse_person(r):
    """(max person confidence, #persons with conf>=0.25, area fraction of best box)."""
    if r is None:
        return np.nan, 0, np.nan
    b = r.boxes
    if b is None or len(b) == 0:
        return 0.0, 0, 0.0
    conf = b.conf.cpu().numpy()
    keep = b.cls.cpu().numpy() == 0
    conf = conf[keep]
    if conf.size == 0:
        return 0.0, 0, 0.0
    wh = b.xywhn.cpu().numpy()[keep]
    top = int(conf.argmax())
    return float(conf.max()), int((conf >= 0.25).sum()), float(wh[top, 2] * wh[top, 3])


def run_yolo(paths, model, args, ydev):
    out = []
    kw = dict(conf=0.01, classes=[0], imgsz=args.imgsz, verbose=False, device=ydev)
    for s in tqdm(range(0, len(paths), args.batch), desc="YOLO person detection"):
        chunk = paths[s:s + args.batch]
        try:
            res = model.predict(chunk, **kw)
        except Exception:  # a broken file in the batch: fall back to one-by-one
            res = []
            for p in chunk:
                try:
                    res.append(model.predict(p, **kw)[0])
                except Exception as e:
                    log(f"WARNING: YOLO failed on {p}: {e}")
                    res.append(None)
        out += [_parse_person(r) for r in res]
    return pd.DataFrame(out, columns=["person_probability", "n_persons_detected", "top_person_box_area"],
                        index=paths)


def yolo_scores(model, imgs_bgr, args, ydev):
    res = model.predict(imgs_bgr, conf=0.001, classes=[0], imgsz=args.imgsz, verbose=False, device=ydev)
    return np.array([float(r.boxes.conf.max()) if (r.boxes is not None and len(r.boxes)) else 0.0
                     for r in res], np.float32)


# ----------------------------------------------------------------------------
# 3. DINOv2 embeddings + clustering
# ----------------------------------------------------------------------------
class _ImageFiles(torch.utils.data.Dataset):
    def __init__(self, paths, tf):
        self.paths, self.tf = paths, tf

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        try:
            img = Image.open(self.paths[i]).convert("RGB")
        except Exception:
            img = Image.new("RGB", (224, 224))
        return self.tf(img)


def load_dino(name, device):
    from transformers import AutoModel
    try:  # eager attention so we can read attention maps later
        m = AutoModel.from_pretrained(name, attn_implementation="eager")
    except (TypeError, ValueError):
        m = AutoModel.from_pretrained(name)
    return m.to(device).eval()


def embed_images(paths, model, device, batch, workers):
    import torchvision.transforms as T

    tf = T.Compose([
        T.Resize((224, 224), interpolation=T.InterpolationMode.BICUBIC),  # whole image, no crop
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    dl = torch.utils.data.DataLoader(_ImageFiles(paths, tf), batch_size=batch, num_workers=workers,
                                     pin_memory=(device == "cuda"))
    nreg = getattr(model.config, "num_register_tokens", 0) or 0
    feats = []
    amp = torch.autocast("cuda", dtype=torch.float16) if device == "cuda" else contextlib.nullcontext()
    with torch.inference_mode():
        for x in tqdm(dl, desc="DINOv2 embeddings"):
            x = x.to(device, non_blocking=True)
            with amp:
                h = model(pixel_values=x).last_hidden_state.float()
            f = torch.cat([h[:, 0], h[:, 1 + nreg:].mean(1)], dim=1)  # CLS + mean patch token
            feats.append(torch.nn.functional.normalize(f, dim=1).cpu())
    return torch.cat(feats).numpy().astype(np.float32)


def cluster_embeddings(E, k, kmin, kmax, seed):
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA
    from sklearn.metrics import silhouette_score

    n = len(E)
    Z = PCA(n_components=min(50, E.shape[1], max(2, n - 1)), random_state=seed).fit_transform(E)
    scores = {}
    if k is None:
        rng = np.random.default_rng(seed)
        samp = rng.choice(n, size=min(n, 5000), replace=False)
        for kk in range(kmin, min(kmax, n - 1) + 1):
            lab = KMeans(n_clusters=kk, n_init=4, random_state=seed).fit_predict(Z)
            scores[kk] = silhouette_score(Z[samp], lab[samp]) if len(set(lab[samp])) > 1 else -1
            log(f"  k={kk:2d} silhouette={scores[kk]:.4f}")
        k = max(scores, key=scores.get) if scores else min(2, n)
    k = max(1, min(k, n))
    labels = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(Z)
    # relabel so cluster 0 is the largest
    order = pd.Series(labels).value_counts().index.tolist()
    remap = {old: new for new, old in enumerate(order)}
    labels = np.array([remap[v] for v in labels])
    return Z, labels, k, scores


def nearest_other_dataset(E, datasets, names, device):
    """Cosine similarity to (and name of) the most similar image from the OTHER dataset."""
    dev = device if device in ("cuda", "cpu") else "cpu"
    Et = torch.from_numpy(E).to(dev)
    sim = np.full(len(E), np.nan, np.float32)
    nn = np.array([""] * len(E), dtype=object)
    for d in np.unique(datasets):
        src = np.where(datasets == d)[0]
        tgt = np.where(datasets != d)[0]
        if len(tgt) == 0:
            continue
        T_ = Et[tgt]
        for s in range(0, len(src), 1024):
            idx = src[s:s + 1024]
            v, a = (Et[idx] @ T_.T).max(1)
            sim[idx] = v.cpu().numpy()
            nn[idx] = names[tgt[a.cpu().numpy()]]
    return sim, nn


def project_2d(Z, seed):
    try:
        import umap
        return umap.UMAP(n_neighbors=30, min_dist=0.1, metric="cosine", random_state=seed).fit_transform(Z), "UMAP"
    except ImportError:
        from sklearn.manifold import TSNE
        log("umap-learn not installed; using t-SNE (slower on big datasets)")
        perp = min(30, max(5, (len(Z) - 1) // 3))
        return TSNE(n_components=2, perplexity=perp, init="pca", random_state=seed).fit_transform(Z), "t-SNE"


# ----------------------------------------------------------------------------
# Image / map helpers
# ----------------------------------------------------------------------------
def load_rgb(path, max_side=512):
    img = Image.open(path).convert("RGB")
    s = max_side / max(img.size)
    if s < 1:
        img = img.resize((max(1, round(img.width * s)), max(1, round(img.height * s))), Image.BILINEAR)
    return np.asarray(img)


def resize_float(a, size_wh):
    return np.asarray(Image.fromarray(a.astype(np.float32)).resize(size_wh, Image.BILINEAR), np.float32)


def norm01(h):
    h = np.clip(np.nan_to_num(h), 0, None)
    m = h.max()
    return h / m if m > 0 else h


def overlay(ax, img, heat, title):
    ax.imshow(img)
    ax.imshow(heat, cmap="jet", alpha=0.45, vmin=0, vmax=1, extent=(0, img.shape[1], img.shape[0], 0))
    ax.set_title(title, fontsize=8)
    ax.axis("off")


def occlusion_map(model, img_rgb, args, ydev):
    """Slide a grey patch over the image; importance = drop in YOLO's best person score."""
    H, W = img_rgb.shape[:2]
    g = args.occ_grid
    ph, pw = max(1, int(np.ceil(2 * H / g))), max(1, int(np.ceil(2 * W / g)))
    img_bgr = np.ascontiguousarray(img_rgb[:, :, ::-1])  # Ultralytics expects BGR arrays
    fill = img_bgr.reshape(-1, 3).mean(0).astype(np.uint8)
    base = yolo_scores(model, [img_bgr], args, ydev)[0]
    boxes = [(int(round(i * H / g)), int(round(j * W / g))) for i in range(g - 1) for j in range(g - 1)]
    heat = np.zeros((H, W), np.float32)
    cnt = np.zeros((H, W), np.float32)
    for s in range(0, len(boxes), args.batch):
        chunk = boxes[s:s + args.batch]
        ims = []
        for y0, x0 in chunk:
            im = img_bgr.copy()
            im[y0:y0 + ph, x0:x0 + pw] = fill
            ims.append(im)
        for (y0, x0), v in zip(chunk, yolo_scores(model, ims, args, ydev)):
            heat[y0:y0 + ph, x0:x0 + pw] += base - v
            cnt[y0:y0 + ph, x0:x0 + pw] += 1
    return float(base), heat / np.maximum(cnt, 1)


def dino_attention(model, img_rgb, device):
    """Last-layer CLS->patch attention (mean over heads), at the image's own aspect ratio."""
    import torchvision.transforms.functional as TF

    h, w = img_rgb.shape[:2]
    s = 224 / min(h, w)
    H, W = max(14, round(h * s / 14) * 14), max(14, round(w * s / 14) * 14)
    if max(H, W) > 448:
        f = 448 / max(H, W)
        H, W = max(14, int(H * f) // 14 * 14), max(14, int(W * f) // 14 * 14)
    x = TF.normalize(TF.to_tensor(Image.fromarray(img_rgb).resize((W, H), Image.BICUBIC)),
                     IMAGENET_MEAN, IMAGENET_STD)[None].to(device)
    with torch.inference_mode():
        out = model(pixel_values=x, output_attentions=True)
    if not out.attentions:
        raise RuntimeError("DINOv2 returned no attentions; upgrade transformers or load with attn_implementation='eager'")
    nreg = getattr(model.config, "num_register_tokens", 0) or 0
    a = out.attentions[-1][0].float().mean(0)[0, 1 + nreg:]
    a = a.reshape(H // 14, W // 14).cpu().numpy()
    return norm01(resize_float(a, (w, h)))


# ----------------------------------------------------------------------------
# 4. Figures
# ----------------------------------------------------------------------------
def group_colors(groups):
    return {g: plt.cm.tab10(i % 10) for i, g in enumerate(sorted(groups))}


def savefig(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def fig_embedding_maps(df, figdir, method, gcol):
    figs = []
    x, y = df.x_2d.values, df.y_2d.values

    fig, ax = plt.subplots(figsize=(9, 7))
    for g in sorted(df.group.unique()):
        m = (df.group == g).values
        ax.scatter(x[m], y[m], s=3, alpha=0.5, color=gcol[g], label=f"{g} (n={m.sum()})")
    ax.legend(markerscale=5, fontsize=8)
    ax.set_title(f"Image similarity map ({method} of DINOv2 embeddings), coloured by dataset\n"
                 "Close points = visually similar images")
    ax.set_xticks([]); ax.set_yticks([])
    savefig(fig, figdir / "01_similarity_map_by_dataset.png")
    figs.append(("01_similarity_map_by_dataset.png",
                 "Each dot is an image; nearby dots look alike. Separate islands mean the datasets look different."))

    fig, ax = plt.subplots(figsize=(9, 7))
    ks = sorted(df.cluster.unique())
    for i, k in enumerate(ks):
        m = (df.cluster == k).values
        ax.scatter(x[m], y[m], s=3, alpha=0.5, color=plt.cm.tab20(i % 20), label=f"C{k} (n={m.sum()})")
        ax.text(np.median(x[m]), np.median(y[m]), f"C{k}", fontsize=10, weight="bold",
                ha="center", va="center", bbox=dict(boxstyle="round", fc="white", alpha=0.7))
    ax.legend(markerscale=5, fontsize=7, ncol=2)
    ax.set_title("Same map, coloured by assigned cluster")
    ax.set_xticks([]); ax.set_yticks([])
    savefig(fig, figdir / "02_similarity_map_by_cluster.png")
    figs.append(("02_similarity_map_by_cluster.png", "Clusters found by KMeans on the DINOv2 embeddings."))

    fig, ax = plt.subplots(figsize=(9, 7))
    sc = ax.scatter(x, y, c=df.person_probability.values, s=3, alpha=0.6, cmap="viridis", vmin=0, vmax=1)
    fig.colorbar(sc, ax=ax, label="YOLO person probability")
    ax.set_title("Same map, coloured by YOLO person probability")
    ax.set_xticks([]); ax.set_yticks([])
    savefig(fig, figdir / "03_similarity_map_by_person_probability.png")
    figs.append(("03_similarity_map_by_person_probability.png",
                 "Shows which visual neighbourhoods YOLO considers human / non-human."))
    return figs


def fig_probability(df, figdir, gcol):
    label_col = next((c for c in df.columns if c.startswith("inria_")
                      and 1 < df[c].nunique() <= 10), None)
    ncol = 2 if label_col else 1
    fig, axes = plt.subplots(1, ncol, figsize=(7 * ncol, 4.5), squeeze=False)
    ax = axes[0, 0]
    bins = np.linspace(0, 1, 41)
    for g in sorted(df.group.unique()):
        v = df.loc[df.group == g, "person_probability"].dropna()
        ax.hist(v, bins=bins, alpha=0.5, density=True, color=gcol[g], label=f"{g} (median {v.median():.2f})")
    ax.set_xlabel("YOLO person probability"); ax.set_ylabel("density")
    ax.set_title("Person probability by dataset"); ax.legend(fontsize=8)
    if label_col:
        ax = axes[0, 1]
        sub = df[df.dataset == "INRIA-Person"]
        labs = sorted(sub[label_col].dropna().unique(), key=str)
        data = [sub.loc[sub[label_col] == l, "person_probability"].dropna().values for l in labs]
        ax.boxplot([d if len(d) else [np.nan] for d in data])
        ax.set_xticks(range(1, len(labs) + 1), [str(l) for l in labs])
        ax.set_title(f"INRIA-Person: probability by '{label_col[6:]}'")
        ax.set_ylabel("YOLO person probability")
    savefig(fig, figdir / "04_person_probability_distributions.png")
    return [("04_person_probability_distributions.png",
             "How confident YOLO is that a human is present, per dataset"
             + (" and per INRIA label (sanity check of YOLO against ground truth)." if label_col else "."))]


def fig_cluster_composition(df, figdir, gcol):
    ks = sorted(df.cluster.unique())
    ct = pd.crosstab(df.cluster, df.group, normalize="index").reindex(ks)
    counts = df.cluster.value_counts().reindex(ks)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(max(8, 0.6 * len(ks) + 3), 8))
    bottom = np.zeros(len(ks))
    for g in ct.columns:
        a1.bar([f"C{k}" for k in ks], ct[g].values, bottom=bottom, color=gcol[g], label=g)
        bottom += ct[g].values
    for i, c in enumerate(counts.values):
        a1.text(i, 1.01, str(c), ha="center", fontsize=7)
    a1.set_ylim(0, 1.08); a1.set_ylabel("share of cluster")
    a1.set_title("Which dataset each cluster is made of (numbers = cluster size)")
    a1.legend(fontsize=8, loc="lower right")
    data = [df.loc[df.cluster == k, "person_probability"].dropna().values for k in ks]
    a2.boxplot([d if len(d) else [np.nan] for d in data])
    a2.set_xticks(range(1, len(ks) + 1), [f"C{k}" for k in ks])
    a2.set_ylabel("YOLO person probability"); a2.set_title("Person probability within each cluster")
    savefig(fig, figdir / "05_cluster_composition.png")
    return [("05_cluster_composition.png",
             "Mixed clusters = images from both datasets that look alike; pure clusters = dataset-specific looks.")]


def fig_cluster_examples(df, E, centroids, figdir, per=8):
    ks = sorted(df.cluster.unique())[:20]
    fig, axes = plt.subplots(len(ks), per, figsize=(per * 1.4, len(ks) * 1.7), squeeze=False)
    for r, k in enumerate(ks):
        idx = np.where(df.cluster.values == k)[0]
        pick = idx[np.argsort(-(E[idx] @ centroids[k]))[:per]]
        for c in range(per):
            ax = axes[r, c]
            ax.axis("off")
            if c < len(pick):
                row = df.iloc[pick[c]]
                try:
                    im = Image.open(row.path).convert("RGB")
                    im.thumbnail((128, 128))
                    ax.imshow(im)
                except Exception:
                    pass
                short = row.group.replace("VITON-HD/", "V/").replace("INRIA-Person", "INRIA")
                ax.set_title(f"{short} p={row.person_probability:.2f}", fontsize=6)
        axes[r, 0].text(-0.15, 0.5, f"C{k}\nn={len(idx)}", transform=axes[r, 0].transAxes,
                        ha="right", va="center", fontsize=9, weight="bold")
    fig.suptitle("Most representative images of each cluster (closest to cluster centre)", y=1.0)
    savefig(fig, figdir / "06_cluster_examples.png")
    return [("06_cluster_examples.png", "What each cluster actually looks like (p = YOLO person probability).")]


def fig_similarity(df, E, centroids, figdir, seed):
    rng = np.random.default_rng(seed)
    figs = []
    groups = sorted(df.group.unique())
    samples = {g: E[rng.permutation(np.where(df.group.values == g)[0])[:2000]] for g in groups}

    def annotate(ax, M, fmt="{:.2f}"):
        if len(M) <= 20:
            for i in range(M.shape[0]):
                for j in range(M.shape[1]):
                    ax.text(j, i, fmt.format(M[i, j]), ha="center", va="center", fontsize=7)

    ks = sorted(centroids)
    C = np.stack([centroids[k] for k in ks])
    G = np.zeros((len(groups), len(groups)))
    for i, a in enumerate(groups):
        for j, b in enumerate(groups):
            S = samples[a] @ samples[b].T
            if a == b:
                n = len(S)
                G[i, j] = (S.sum() - np.trace(S)) / (n * n - n) if n > 1 else np.nan
            else:
                G[i, j] = S.mean()

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 6))
    M = C @ C.T
    im = a1.imshow(M, cmap="magma"); fig.colorbar(im, ax=a1, shrink=0.8)
    a1.set_xticks(range(len(ks)), [f"C{k}" for k in ks], fontsize=7)
    a1.set_yticks(range(len(ks)), [f"C{k}" for k in ks], fontsize=7)
    a1.set_title("Cosine similarity between cluster centres"); annotate(a1, M)
    im = a2.imshow(G, cmap="magma"); fig.colorbar(im, ax=a2, shrink=0.8)
    a2.set_xticks(range(len(groups)), groups, rotation=30, ha="right", fontsize=8)
    a2.set_yticks(range(len(groups)), groups, fontsize=8)
    a2.set_title("Average image-to-image similarity\nwithin (diagonal) and between datasets"); annotate(a2, G, "{:.3f}")
    savefig(fig, figdir / "07_similarity_heatmaps.png")
    figs.append(("07_similarity_heatmaps.png",
                 "Higher = more alike. A low off-diagonal value means the two datasets look very different."))

    fig, ax = plt.subplots(figsize=(9, 5))
    bins = np.linspace(-0.2, 1, 80)
    for i, a in enumerate(groups):
        for b in groups[i:]:
            S = samples[a] @ samples[b].T
            v = S[np.triu_indices(len(S), 1)] if a == b else S.ravel()
            if v.size > 200_000:
                v = rng.choice(v, 200_000, replace=False)
            ls = "-" if a == b else "--"
            ax.hist(v, bins=bins, density=True, histtype="step", lw=1.6, ls=ls,
                    label=(f"within {a}" if a == b else f"{a}  vs  {b}"))
    ax.set_xlabel("cosine similarity of DINOv2 embeddings"); ax.set_ylabel("density")
    ax.set_title("Distribution of pairwise image similarity (solid = within, dashed = between)")
    ax.legend(fontsize=8)
    savefig(fig, figdir / "08_similarity_distributions.png")
    figs.append(("08_similarity_distributions.png",
                 "Overlap between solid and dashed curves = how interchangeable the datasets are visually."))
    return figs


def fig_choose_k(scores, k, figdir):
    if not scores:
        return []
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot(list(scores), list(scores.values()), "o-")
    ax.axvline(k, color="r", ls="--", label=f"chosen k={k}")
    ax.set_xlabel("number of clusters k"); ax.set_ylabel("silhouette score"); ax.legend()
    ax.set_title("Choosing the number of clusters")
    savefig(fig, figdir / "09_choosing_k.png")
    return [("09_choosing_k.png", "Silhouette score per k; the highest was used.")]


# ----------------------------------------------------------------------------
# 5. Explanations: what parts of the image matter
# ----------------------------------------------------------------------------
def run_explanations(df, args, yolo, ydev, dino, device, figdir, outdir):
    figs = []

    # ---- per-image examples from every dataset group (high / mid / low person probability)
    examples = []
    for g, sub in df.dropna(subset=["person_probability"]).groupby("group", sort=True):
        s = sub.sort_values("person_probability", ascending=False)
        idx = np.unique(np.linspace(0, len(s) - 1, args.examples_per_group).round().astype(int))
        examples += [(g, s.iloc[i]) for i in idx]
    if examples:
        fig, axes = plt.subplots(len(examples), 3, figsize=(10, 3.3 * len(examples)), squeeze=False)
        for r, (g, row) in enumerate(tqdm(examples, desc="Explaining example images")):
            img = load_rgb(row.path)
            base, heat = occlusion_map(yolo, img, args, ydev)
            att = dino_attention(dino, img, device)
            axes[r, 0].imshow(img); axes[r, 0].axis("off")
            axes[r, 0].set_title(f"{g}\n{row.image_name}\nperson p={base:.2f}, cluster C{row.cluster}", fontsize=8)
            overlay(axes[r, 1], img, norm01(heat), "YOLO: hiding red areas lowers\nthe person score most")
            overlay(axes[r, 2], img, att, "DINOv2: areas that drive\nsimilarity / clustering")
        savefig(fig, figdir / "10_explanations_examples.png")
        figs.append(("10_explanations_examples.png",
                     "Middle column answers 'what tells YOLO there is a human'; right column answers "
                     "'what the similarity model looks at when grouping images'."))

    # ---- VITON-HD averaged maps and body-part importance
    vit = df[(df.dataset == "VITON-HD") & (df.subfolder == "image")]
    if vit.empty:
        log("No VITON-HD person photos (image/ folder) selected; skipping VITON-HD importance maps")
        return figs
    n = min(args.occlusion_samples, len(vit))
    sample = vit.sample(n, random_state=args.seed)
    Wc, Hc = AVG_SIZE
    mean_img = np.zeros((Hc, Wc, 3), np.float64)
    mean_occ = np.zeros((Hc, Wc), np.float64)
    mean_att = np.zeros((Hc, Wc), np.float64)
    L = len(PARSE_LABELS)
    part_occ, part_att, part_px = np.zeros(L), np.zeros(L), np.zeros(L)
    n_parse = 0
    for row in tqdm(list(sample.itertuples()), desc="VITON-HD importance maps"):
        img = load_rgb(row.path)
        _, heat = occlusion_map(yolo, img, args, ydev)
        occ = norm01(resize_float(heat, AVG_SIZE))
        att = norm01(resize_float(dino_attention(dino, img, device), AVG_SIZE))
        mean_img += np.asarray(Image.fromarray(img).resize(AVG_SIZE, Image.BILINEAR), np.float64)
        mean_occ += occ
        mean_att += att
        pp = Path(row.path).parent.parent / "image-parse-v3" / (Path(row.path).stem + ".png")
        if pp.exists():
            lab = np.array(Image.open(pp).resize(AVG_SIZE, Image.NEAREST))
            if lab.ndim == 2 and lab.max() < L:
                ro = occ / (occ.mean() + 1e-8)  # 1.0 = as important as the average pixel
                ra = att / (att.mean() + 1e-8)
                for lv in np.unique(lab):
                    m = lab == lv
                    part_occ[lv] += ro[m].sum(); part_att[lv] += ra[m].sum(); part_px[lv] += m.sum()
                n_parse += 1
    mean_img = (mean_img / n).astype(np.uint8)
    mean_occ, mean_att = norm01(mean_occ / n), norm01(mean_att / n)
    np.save(outdir / "viton_mean_yolo_importance.npy", mean_occ)
    np.save(outdir / "viton_mean_dino_attention.npy", mean_att)

    fig, axes = plt.subplots(1, 3, figsize=(12, 5.5))
    axes[0].imshow(mean_img); axes[0].axis("off"); axes[0].set_title(f"Average VITON-HD photo (n={n})")
    overlay(axes[1], mean_img, mean_occ, "Average YOLO importance\n(where the 'human' evidence is)")
    overlay(axes[2], mean_img, mean_att, "Average DINOv2 attention\n(what drives similarity / clusters)")
    savefig(fig, figdir / "11_viton_average_importance.png")
    figs.append(("11_viton_average_importance.png",
                 "Averaged over VITON-HD person photos, which are all aligned, so this shows the regions "
                 "that matter most across the whole dataset."))

    if n_parse:
        tbl = pd.DataFrame({
            "body_part": PARSE_LABELS,
            "pixel_share": part_px / part_px.sum(),
            "yolo_relative_importance": np.divide(part_occ, part_px, out=np.full(L, np.nan), where=part_px > 0),
            "dino_relative_importance": np.divide(part_att, part_px, out=np.full(L, np.nan), where=part_px > 0),
        })
        tbl.to_csv(outdir / "viton_bodypart_importance.csv", index=False)
        t = tbl[tbl.pixel_share > 0.002].sort_values("yolo_relative_importance")
        y = np.arange(len(t))
        fig, ax = plt.subplots(figsize=(8, 0.4 * len(t) + 2))
        ax.barh(y - 0.2, t.yolo_relative_importance, 0.4, label="YOLO person detection")
        ax.barh(y + 0.2, t.dino_relative_importance, 0.4, label="DINOv2 similarity/clustering")
        ax.set_yticks(y, [f"{b} ({s:.1%} of pixels)" for b, s in zip(t.body_part, t.pixel_share)], fontsize=8)
        ax.axvline(1, color="k", ls=":", lw=1)
        ax.set_xlabel("relative importance (1.0 = average pixel; >1 = more important)")
        ax.set_title(f"VITON-HD: importance of each body part\n(using image-parse-v3 labels, {n_parse} images)")
        ax.legend(fontsize=8)
        savefig(fig, figdir / "12_viton_bodypart_importance.png")
        figs.append(("12_viton_bodypart_importance.png",
                     "Which segmented body parts carry the most weight for detecting the person and for "
                     "grouping images."))
    else:
        log("No usable image-parse-v3 maps found; skipping body-part chart")
    return figs


# ----------------------------------------------------------------------------
# 5b. Extra measurements: cache helper, image attributes, body pose, ground truth
# ----------------------------------------------------------------------------
def short(group):
    return group.replace("VITON-HD/", "V/").replace("INRIA-Person", "INRIA")


def cached_table(cache_path: Path, paths, compute_fn):
    """Per-image table cached by path, so reruns only process new images."""
    cached = pd.read_csv(cache_path, index_col=0) if cache_path.exists() else pd.DataFrame()
    todo = [p for p in paths if p not in cached.index]
    if todo:
        cached = pd.concat([cached, compute_fn(todo)])
        cached = cached[~cached.index.duplicated(keep="last")]
        cached.to_csv(cache_path)
    return cached.reindex(paths)


def image_attributes(path):
    """Simple, interpretable measurements of the whole image."""
    import cv2

    try:
        with Image.open(path) as im:
            w0, h0 = im.size
        rgb = load_rgb(path)
    except Exception:
        return dict.fromkeys(IMAGE_ATTRS, np.nan)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    g = gray.astype(np.float32)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    r, gg, b = (rgb[..., i].astype(np.float32) for i in range(3))
    rg, yb = r - gg, 0.5 * (r + gg) - b
    H, W = g.shape
    m = g.mean() + 1e-6
    return dict(
        brightness=float(g.mean()),                                         # exposure
        contrast=float(g.std()),
        sharpness_log=float(np.log1p(cv2.Laplacian(g, cv2.CV_32F).var())),  # blur
        saturation=float(hsv[..., 1].mean()),                               # ~0 => black & white
        colorfulness=float(np.hypot(rg.std(), yb.std()) + 0.3 * np.hypot(rg.mean(), yb.mean())),
        light_asym_lr=float(abs(g[:, :W // 2].mean() - g[:, W // 2:].mean()) / m),  # side lighting
        light_asym_tb=float(abs(g[:H // 2].mean() - g[H // 2:].mean()) / m),        # top/bottom lighting
        edge_density=float((cv2.Canny(gray, 100, 200) > 0).mean()),         # clutter / texture
        aspect_ratio=float(h0 / w0),                                        # >1 = portrait
        megapixels=float(w0 * h0 / 1e6),                                    # resolution
    )


def compute_attributes(paths, workers):
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=max(1, workers * 2)) as ex:
        rows = list(tqdm(ex.map(image_attributes, paths), total=len(paths), desc="Image attributes"))
    return pd.DataFrame(rows, index=paths)


def _parse_pose(r):
    """Body-pose measurements of the most confident person (COCO 17 keypoints)."""
    out = dict.fromkeys(POSE_ATTRS, np.nan)
    if r is None or r.boxes is None or len(r.boxes) == 0 or r.keypoints is None or r.keypoints.conf is None:
        return out
    i = int(r.boxes.conf.argmax())
    xy = r.keypoints.xy[i].cpu().numpy()
    vis = r.keypoints.conf[i].cpu().numpy() > 0.5
    x1, y1, x2, y2 = r.boxes.xyxy[i].cpu().numpy()
    bh = max(float(y2 - y1), 1.0)
    out["kp_visible_frac"] = float(vis.mean())        # how much of the body is visible
    out["face_visible"] = float(vis[:5].mean())       # nose, eyes, ears
    if vis[5] and vis[6]:                             # narrow shoulders => body turned sideways
        out["shoulder_width_ratio"] = float(np.linalg.norm(xy[5] - xy[6]) / bh)
    if vis[[5, 6, 11, 12]].all():                     # torso lean away from vertical
        v = (xy[5] + xy[6]) / 2 - (xy[11] + xy[12]) / 2
        out["body_tilt_deg"] = float(np.degrees(np.arctan2(abs(v[0]), abs(v[1]) + 1e-6)))
    return out


def run_pose(paths, model, args, ydev):
    out = []
    kw = dict(conf=0.1, imgsz=args.imgsz, verbose=False, device=ydev)
    for s in tqdm(range(0, len(paths), args.batch), desc="YOLO pose"):
        chunk = paths[s:s + args.batch]
        try:
            res = model.predict(chunk, **kw)
        except Exception:
            res = []
            for p in chunk:
                try:
                    res.append(model.predict(p, **kw)[0])
                except Exception:
                    res.append(None)
        out += [_parse_pose(r) for r in res]
    return pd.DataFrame(out, index=paths)


def assign_ground_truth(df):
    """has_person: 1 = image contains a person, 0 = it doesn't, NaN = unknown."""
    gt = pd.Series(np.nan, index=df.index, dtype=float)
    viton = df.dataset == "VITON-HD"
    gt[viton & (df.subfolder == "image")] = 1.0
    gt[viton & (df.subfolder == "cloth")] = 0.0
    inria = df.dataset == "INRIA-Person"
    if inria.any():
        def to01(v):
            s = str(v).lower()
            if any(k in s for k in ("neg", "no_person", "background")) or s in ("0", "false", "no"):
                return 0.0
            if any(k in s for k in ("pos", "person", "pedestrian")) or s in ("1", "true", "yes"):
                return 1.0
            return np.nan

        lab = next((c for c in df.columns if c.startswith("inria_")
                    and df.loc[inria, c].dropna().astype(str).nunique() == 2), None)
        if lab:
            gt[inria] = df.loc[inria, lab].map(to01)
            log(f"INRIA ground truth taken from column '{lab}'")
        else:
            neg_split = df.loc[inria, "split"].astype(str).str.lower().str.contains("neg")
            gt[inria] = np.where(neg_split, 0.0, 1.0)
            log("INRIA has no person/no-person label column; treating INRIA images as containing a "
                "person (unless their split name contains 'neg')")
    df["has_person"] = gt


# ----------------------------------------------------------------------------
# 5c. More figures (adapted from the LFW face-analysis script)
# ----------------------------------------------------------------------------
def montage_rows(rows, path, title, per_row=10):
    """rows: list of (row_label, [(image_path, caption), ...])"""
    rows = [r for r in rows if r[1]]
    if not rows:
        return False
    fig, axes = plt.subplots(len(rows), per_row + 1, figsize=(1.5 * (per_row + 1), 1.9 * len(rows)),
                             squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for r, (label, items) in enumerate(rows):
        axes[r, 0].text(0.95, 0.5, label, ha="right", va="center", fontsize=8, transform=axes[r, 0].transAxes)
        for k, (p, cap) in enumerate(items[:per_row]):
            try:
                im = Image.open(p).convert("RGB")
                im.thumbnail((160, 160))
                axes[r, k + 1].imshow(im)
            except Exception:
                pass
            axes[r, k + 1].set_title(cap, fontsize=6)
    fig.suptitle(title)
    savefig(fig, path)
    return True


def eigen_images(df, figdir, seed, size=(48, 64), n_comp=150):
    """Pixel-space SVD/PCA baseline (Brunton & Kutz, Ch. 1). Returns a whitened representation."""
    from sklearn.decomposition import PCA

    W, H = size
    paths = df.path.tolist()
    X = np.full((len(paths), W * H), 0.5, np.float32)
    for i, p in enumerate(tqdm(paths, desc="Eigen-images (pixels)")):
        try:
            with Image.open(p) as im:
                im.draft("L", (W * 2, H * 2))
                X[i] = np.asarray(im.convert("L").resize(size, Image.BILINEAR), np.float32).ravel() / 255
        except Exception:
            pass
    rng = np.random.default_rng(seed)
    fit = rng.choice(len(X), size=min(len(X), 10000), replace=False)
    nc = int(min(n_comp, len(fit) - 1, X.shape[1]))
    pca = PCA(n_components=nc, svd_solver="randomized", random_state=seed).fit(X[fit])
    C = pca.transform(X)
    figs = []

    fig = plt.figure(figsize=(14, 7.5))
    ax = fig.add_subplot(2, 9, 1)
    ax.imshow(pca.mean_.reshape(H, W), cmap="gray"); ax.set_title("mean image", fontsize=8); ax.axis("off")
    for k in range(min(16, nc)):
        ax = fig.add_subplot(2, 9, k + 2 + (k >= 8))
        ax.imshow(pca.components_[k].reshape(H, W), cmap="RdBu_r")
        ax.set_title(f"eigen-image {k + 1}", fontsize=8); ax.axis("off")
    fig.suptitle("Eigen-images: the mean image and the top principal components of raw pixels")
    savefig(fig, figdir / "14a_eigenimages.png")
    figs.append(("14a_eigenimages.png",
                 "Pixel-level patterns that vary most across all images (silhouette, background, lighting)."))

    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(15, 4.5))
    a1.semilogy(pca.singular_values_, "o-", ms=2); a1.set(title="Singular values σk", xlabel="k")
    a2.plot(np.cumsum(pca.explained_variance_ratio_)); a2.set(title="Cumulative energy", xlabel="rank r")
    person = np.flatnonzero((df.group == "VITON-HD/image").values)
    i = int(person[0]) if len(person) else 0
    ranks = sorted({r for r in (5, 25, 75, nc) if r <= nc})
    recon = [X[i]] + [pca.mean_ + C[i, :r] @ pca.components_[:r] for r in ranks]
    a3.imshow(np.hstack([np.clip(r, 0, 1).reshape(H, W) for r in recon]), cmap="gray"); a3.axis("off")
    a3.set_title("original | rank " + " | ".join(map(str, ranks)))
    savefig(fig, figdir / "14b_svd_spectrum_reconstruction.png")
    figs.append(("14b_svd_spectrum_reconstruction.png",
                 "How quickly pixel variance is captured by a few components, and what low-rank versions look like."))

    s = min(3, nc - 1)  # drop the first few modes, which are mostly global lighting
    rep = C[:, s:] / np.sqrt(pca.explained_variance_[s:])
    rep /= np.linalg.norm(rep, axis=1, keepdims=True) + 1e-8
    return rep.astype(np.float32), figs


def fig_detection_roc(df, E, P, figdir, seed):
    """Like the LFW verification figure: YOLO vs ground truth, plus two learned baselines."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import auc, roc_curve
    from sklearn.model_selection import StratifiedKFold, cross_val_predict

    m = (df.has_person.notna() & df.person_probability.notna()).values
    metrics = {f"detection rate @0.5 [{g}]": float((sub.person_probability >= 0.5).mean())
               for g, sub in df[m].groupby("group")}
    y = df.has_person.values[m].astype(int)
    prob = df.person_probability.values[m]
    if len(np.unique(y)) < 2 or np.bincount(y).min() < 5:
        log("Need both person and no-person images for ROC curves; skipping 13_detection_roc")
        return [], metrics
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    scores = {"YOLO person probability": prob}
    for name, X in (("DINOv2 features + logistic regression", E[m]),
                    ("Pixel PCA (eigen-images) + logistic regression", P[m])):
        log(f"Cross-validating baseline: {name}")
        scores[name] = cross_val_predict(LogisticRegression(max_iter=2000), X, y, cv=cv,
                                         method="predict_proba")[:, 1]

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.8))
    bins = np.linspace(0, 1, 41)
    a1.hist(prob[y == 1], bins=bins, alpha=0.6, label="image contains a person")
    a1.hist(prob[y == 0], bins=bins, alpha=0.6, label="no person (e.g. garment only)")
    for name, s in scores.items():
        fpr, tpr, thr = roc_curve(y, s)
        A = auc(fpr, tpr)
        metrics[f"AUC [{name}]"] = float(A)
        a2.plot(fpr, tpr, label=f"{name} (AUC {A:.3f})")
        if name.startswith("YOLO"):
            j = int(np.argmax(tpr - fpr))
            t = float(min(thr[j], 1.0))
            metrics["YOLO best threshold (Youden J)"] = t
            metrics["YOLO accuracy @0.5"] = float(((prob >= 0.5) == y).mean())
            metrics["YOLO accuracy @best threshold"] = float(((prob >= t) == y).mean())
            a1.axvline(t, color="k", ls="--", label=f"best threshold = {t:.2f}")
    a1.set(title="YOLO person probability vs ground truth", xlabel="person probability", ylabel="count")
    a1.legend(fontsize=8)
    a2.plot([0, 1], [0, 1], "k:")
    a2.set(title="ROC: YOLO vs learned baselines", xlabel="false positive rate", ylabel="true positive rate")
    a2.legend(fontsize=8)
    savefig(fig, figdir / "13_detection_roc.png")
    return [("13_detection_roc.png",
             "Left: how well YOLO's score separates images with and without people. Right: ROC curves for "
             "YOLO and for simple classifiers trained on deep (DINOv2) and pixel (eigen-image) features.")], metrics


def fig_cluster_stats(df, figdir):
    """Like the LFW cluster stats: sizes, purity, and agreement with the dataset labels."""
    from sklearn import metrics as skm

    y, c = pd.factorize(df.group)[0], df.cluster.values
    res = dict(n_images=len(df), n_clusters=int(df.cluster.nunique()),
               ARI=float(skm.adjusted_rand_score(y, c)),
               NMI=float(skm.normalized_mutual_info_score(y, c)),
               homogeneity=float(skm.homogeneity_score(y, c)),    # each cluster = one dataset group?
               completeness=float(skm.completeness_score(y, c)))  # each group = one cluster?
    ct = pd.crosstab(df.cluster, df.group)
    sizes = ct.sum(1).sort_values(ascending=False)
    purity = ct.max(1) / ct.sum(1)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4))
    a1.bar([f"C{k}" for k in sizes.index], sizes.values)
    a1.set(title="Cluster sizes", ylabel="images"); a1.tick_params(axis="x", rotation=90, labelsize=7)
    a2.hist(purity, bins=np.linspace(0, 1, 21))
    a2.set(title="Cluster purity (share of the cluster's largest dataset group)", xlabel="purity",
           ylabel="clusters")
    savefig(fig, figdir / "15_cluster_stats.png")
    return [("15_cluster_stats.png",
             f"Cluster sizes and purity. Agreement with dataset labels: ARI={res['ARI']:.2f}, "
             f"NMI={res['NMI']:.2f}, homogeneity={res['homogeneity']:.2f}, "
             f"completeness={res['completeness']:.2f}.")], res


def fig_maps_extra(df, XYp, figdir, gcol, method):
    from matplotlib.offsetbox import AnnotationBbox, OffsetImage

    figs = []
    x, y = df.x_2d.values, df.y_2d.values

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    for ax, (xx, yy), ttl in ((axes[0], (x, y), "DINOv2 embedding (deep features)"),
                              (axes[1], (XYp[:, 0], XYp[:, 1]), "pixel space (eigen-images)")):
        for g in sorted(df.group.unique()):
            mm = (df.group == g).values
            ax.scatter(xx[mm], yy[mm], s=3, alpha=0.5, color=gcol[g], label=g)
        ax.set_title(f"{method} of {ttl}"); ax.set_xticks([]); ax.set_yticks([])
    axes[0].legend(markerscale=5, fontsize=8)
    savefig(fig, figdir / "16a_map_dino_vs_pixels.png")
    figs.append(("16a_map_dino_vs_pixels.png",
                 "Same images arranged by deep features (left) and by raw pixels (right)."))

    fig, ax = plt.subplots(figsize=(14, 14))
    ax.scatter(x, y, s=1, c="lightgrey")
    for r in df.sample(min(350, len(df)), random_state=0).itertuples():
        try:
            im = Image.open(r.path).convert("RGB")
            im.thumbnail((40, 40))
            ax.add_artist(AnnotationBbox(OffsetImage(np.asarray(im), zoom=1), (r.x_2d, r.y_2d), frameon=False))
        except Exception:
            pass
    ax.set_title(f"{method} with thumbnails: look for neighbourhoods of pose, background, lighting, colour")
    ax.set_xticks([]); ax.set_yticks([])
    savefig(fig, figdir / "16b_map_thumbnails.png")
    figs.append(("16b_map_thumbnails.png", "The similarity map with actual images placed on it."))

    attrs = [a for a in ("brightness", "saturation", "sharpness_log", "colorfulness",
                         "kp_visible_frac", "body_tilt_deg") if a in df and df[a].notna().any()]
    if attrs:
        nr = math.ceil(len(attrs) / 3)
        fig, axes = plt.subplots(nr, 3, figsize=(15, 4.5 * nr), squeeze=False)
        for ax, a in zip(axes.ravel(), attrs):
            v = df[a].values.astype(float)
            nan = np.isnan(v)
            lo, hi = np.nanpercentile(v, [2, 98])
            ax.scatter(x[nan], y[nan], s=1, c="lightgrey")
            sc = ax.scatter(x[~nan], y[~nan], s=2, c=v[~nan], cmap="viridis", vmin=lo, vmax=hi)
            fig.colorbar(sc, ax=ax); ax.set_title(a); ax.set_xticks([]); ax.set_yticks([])
        for ax in axes.ravel()[len(attrs):]:
            ax.axis("off")
        fig.suptitle("Is lighting / colour / sharpness / pose organised in the similarity map? (grey = not measured)")
        savefig(fig, figdir / "16c_map_colored_by_attributes.png")
        figs.append(("16c_map_colored_by_attributes.png",
                     "Whether image properties line up with the clusters the similarity model found."))
    return figs


def fig_montages(df, figdir):
    figs = []
    ct = pd.crosstab(df.cluster, df.group)
    purity, sizes = ct.max(1) / ct.sum(1), ct.sum(1)
    rows = []
    for k, p in purity[sizes >= 4].sort_values().head(10).items():
        members = df[df.cluster == k]
        comp = ", ".join(f"{short(g)} {n}" for g, n in ct.loc[k][ct.loc[k] > 0].items())
        rows.append((f"C{k}  purity={p:.2f}\n{comp}",
                     [(r.path, f"{short(r.group)} p={r.person_probability:.2f}")
                      for r in members.sample(min(10, len(members)), random_state=0).itertuples()]))
    if montage_rows(rows, figdir / "17a_most_mixed_clusters.png",
                    "Clusters that MIX datasets: what do these images share?"):
        figs.append(("17a_most_mixed_clusters.png", "The clusters least dominated by a single dataset."))

    rows = []
    for g, sub in df[df.has_person == 1].groupby("group"):
        rows.append((f"MISSED people\n{g}", [(r.path, f"p={r.person_probability:.2f}")
                                              for r in sub.nsmallest(10, "person_probability").itertuples()]))
    for g, sub in df[df.has_person == 0].groupby("group"):
        rows.append((f"FALSE ALARMS\n{g}", [(r.path, f"p={r.person_probability:.2f}")
                                             for r in sub.nlargest(10, "person_probability").itertuples()]))
    if montage_rows(rows, figdir / "17b_detection_failures.png",
                    "Where YOLO fails: people it scored lowest, and person-free images it scored highest"):
        figs.append(("17b_detection_failures.png",
                     "The worst misses and false alarms per dataset group."))
    return figs


def attribute_analysis(df, figdir, seed):
    """Like the LFW difficulty analysis, with YOLO's person probability as the 'easiness' score."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.inspection import permutation_importance
    from sklearn.model_selection import train_test_split

    d = df[(df.has_person == 1) & df.person_probability.notna()]
    attrs = [a for a in IMAGE_ATTRS + POSE_ATTRS
             if a in d and d[a].notna().sum() >= 30 and d[a].nunique() > 1]
    if len(d) < 50 or not attrs:
        log("Too few person images for the attribute analysis; skipping")
        return []
    log(f"Attribute analysis on {len(d)} person images; {(d.person_probability < 0.5).mean():.1%} scored below 0.5")
    figs = []

    rho = d[attrs].corrwith(d.person_probability, method="spearman").dropna().sort_values()
    fig, ax = plt.subplots(figsize=(7, 0.35 * len(rho) + 1.5))
    rho.plot.barh(ax=ax, color=["tab:red" if v < 0 else "tab:green" for v in rho])
    ax.axvline(0, color="k", lw=0.8)
    ax.set(title="Spearman correlation with YOLO person probability\n(images that contain a person)", xlabel="ρ")
    savefig(fig, figdir / "18a_attribute_correlations.png")
    figs.append(("18a_attribute_correlations.png",
                 "Green = higher values make the person easier to detect; red = harder."))

    nr = math.ceil(len(attrs) / 4)
    fig, axes = plt.subplots(nr, 4, figsize=(18, 3.4 * nr), squeeze=False)
    for ax, a in zip(axes.ravel(), attrs):
        s = d[[a, "person_probability"]].dropna()
        bins = pd.qcut(s[a].rank(method="first"), 10, labels=False)
        g = s.groupby(bins).agg(x=(a, "median"), m=("person_probability", "mean"),
                                det=("person_probability", lambda v: (v >= 0.5).mean()))
        ax.plot(g.x, g.m, "o-"); ax.set_ylim(0, 1.02); ax.set_title(a, fontsize=9)
        ax.set_xlabel("decile median", fontsize=8)
        ax2 = ax.twinx(); ax2.plot(g.x, g.det, "s--", color="tab:orange"); ax2.set_ylim(0, 1.02)
    for ax in axes.ravel()[len(attrs):]:
        ax.axis("off")
    fig.suptitle("Mean person probability (blue) and detection rate at p≥0.5 (orange) across attribute deciles")
    savefig(fig, figdir / "18b_attribute_deciles.png")
    figs.append(("18b_attribute_deciles.png",
                 "How detection changes from the lowest to the highest 10% of each attribute."))

    Xtr, Xte, ytr, yte = train_test_split(d[attrs], d.person_probability, test_size=0.25, random_state=seed)
    model = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=seed).fit(Xtr, ytr)
    pi = permutation_importance(model, Xte, yte, n_repeats=10, random_state=seed)
    imp = pd.Series(pi.importances_mean, attrs).sort_values()
    fig, ax = plt.subplots(figsize=(7, 0.35 * len(imp) + 1.5))
    imp.plot.barh(ax=ax, xerr=pd.Series(pi.importances_std, attrs)[imp.index])
    ax.set(title=f"Permutation importance for predicting person probability\n(test R²={model.score(Xte, yte):.2f})")
    savefig(fig, figdir / "18c_attribute_importance.png")
    figs.append(("18c_attribute_importance.png",
                 "Which attributes a model relies on most to predict how detectable a person is."))

    hard, easy = d.nsmallest(20, "person_probability"), d.nlargest(20, "person_probability")
    def items(sub):
        return [(r.path, f"{short(r.group)} p={r.person_probability:.2f}") for r in sub.itertuples()]
    if montage_rows([("hardest", items(hard.iloc[:10])), ("", items(hard.iloc[10:])),
                     ("easiest", items(easy.iloc[:10])), ("", items(easy.iloc[10:]))],
                    figdir / "18d_hardest_vs_easiest.png", "Lowest vs highest YOLO person probability"):
        figs.append(("18d_hardest_vs_easiest.png", "The hardest and easiest people to detect."))
    return figs


# ----------------------------------------------------------------------------
# 6. Report
# ----------------------------------------------------------------------------
def write_report(outdir, figs, df, cluster_summary, k, method, metrics=None):
    parts = [
        "<!doctype html><html><head><meta charset='utf-8'><title>Person Dataset Analysis</title>",
        "<style>body{font-family:system-ui,sans-serif;max-width:1100px;margin:24px auto;padding:0 16px;color:#222}"
        "img{max-width:100%;border:1px solid #ddd;border-radius:6px}table{border-collapse:collapse;font-size:12px}"
        "td,th{border:1px solid #ccc;padding:3px 6px}figure{margin:28px 0}figcaption{color:#555}</style></head><body>",
        "<h1>Person Dataset Analysis</h1>",
        f"<p>{len(df)} images. Groups: "
        + ", ".join(f"{html.escape(g)} = {c}" for g, c in df.group.value_counts().items())
        + f". {k} clusters from DINOv2 embeddings; 2-D map via {method}. Full table: <code>results.csv</code>.</p>",
    ]
    for title, m in (metrics or {}).items():
        if m:
            parts.append(f"<h2>{html.escape(title)}</h2>")
            parts.append(pd.Series(m, name="value").to_frame().to_html(float_format=lambda x: f"{x:.3f}"))
    parts += ["<h2>Clusters</h2>", cluster_summary.to_html(float_format=lambda x: f"{x:.3f}")]
    for f, cap in figs:
        parts.append(f"<figure><img src='figures/{f}'><figcaption>{html.escape(cap)}</figcaption></figure>")
    parts.append("<h2>First rows of results.csv</h2>")
    parts.append(df.drop(columns=["path"]).head(25).to_html(index=False, float_format=lambda x: f"{x:.3f}"))
    parts.append("</body></html>")
    (outdir / "report.html").write_text("\n".join(parts), encoding="utf-8")


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    args = parse_args()
    outdir = Path(args.out)
    figdir = outdir / "figures"
    figdir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data_dir)
    cache_dir = data_dir / "cache"  # large files stay out of the GitHub folder
    cache_dir.mkdir(parents=True, exist_ok=True)
    viton_root = Path(args.viton_root) if args.viton_root else find_viton_root(data_dir)
    device = get_device(args.device)
    ydev = "0" if device == "cuda" else device
    log(f"Device: {device}")
    log(f"VITON-HD: {viton_root}")
    log(f"Results:  {outdir}")

    # ---- 1. collect
    rows = []
    if not args.skip_inria:
        if args.inria_dir:
            rows += collect_inria_folder(Path(args.inria_dir), args.max_per_folder)
        else:
            rows += export_inria(args.inria_dataset, data_dir / "inria_person", args.max_per_folder)
    rows += collect_viton(viton_root, args.viton_folders, args.max_per_folder)
    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit("No images found. Check --viton-root and --viton-folders.")
    log("Images per group:\n" + df.group.value_counts().to_string())
    paths = df.path.tolist()

    # ---- 2. YOLO (cached by path so reruns are fast)
    from ultralytics import YOLO

    yolo = YOLO(args.yolo_weights)
    ycols = ["person_probability", "n_persons_detected", "top_person_box_area"]
    ytab = cached_table(cache_dir / f"yolo_{Path(args.yolo_weights).stem}.csv", paths,
                        lambda todo: run_yolo(todo, yolo, args, ydev))
    df[ycols] = ytab[ycols].values
    df["n_persons_detected"] = df["n_persons_detected"].fillna(0).astype(int)

    # ---- 2b. body pose (angle / visibility) and image attributes (lighting, colour, blur...)
    if not args.skip_pose:
        pose_model = YOLO(args.pose_weights)
        ptab = cached_table(cache_dir / f"pose_{Path(args.pose_weights).stem}.csv", paths,
                            lambda todo: run_pose(todo, pose_model, args, ydev))
        for c in POSE_ATTRS:
            df[c] = ptab[c].values
        del pose_model
    atab = cached_table(cache_dir / "image_attributes.csv", paths,
                        lambda todo: compute_attributes(todo, args.workers))
    for c in IMAGE_ATTRS:
        df[c] = atab[c].values
    assign_ground_truth(df)

    # ---- 3. embeddings (cached) + clustering
    dino = load_dino(args.embed_model, device)
    cache_e = cache_dir / f"embeddings_{args.embed_model.replace('/', '_')}.npz"
    emb = {}
    if cache_e.exists():
        z = np.load(cache_e, allow_pickle=True)
        emb = dict(zip(z["paths"].tolist(), z["E"]))
    todo = [p for p in paths if p not in emb]
    if todo:
        emb.update(zip(todo, embed_images(todo, dino, device, args.batch, args.workers)))
        np.savez(cache_e, paths=np.array(list(emb), dtype=object), E=np.stack(list(emb.values())))
    E = np.stack([emb[p] for p in paths]).astype(np.float32)

    log("Clustering...")
    Z, labels, k, scores = cluster_embeddings(E, args.k, args.k_min, args.k_max, args.seed)
    df["cluster"] = labels
    centroids = {}
    for c in range(k):
        v = E[labels == c].mean(0)
        centroids[c] = v / (np.linalg.norm(v) + 1e-8)
    df["similarity_to_cluster_center"] = [float(E[i] @ centroids[c]) for i, c in enumerate(labels)]

    log("Nearest neighbours across datasets...")
    sim, nn = nearest_other_dataset(E, df.dataset.values, df.image_name.values, device)
    df["nn_sim_other_dataset"] = sim
    df["nn_other_dataset_image"] = nn

    log("2-D projection...")
    XY, method = project_2d(Z, args.seed)
    df["x_2d"], df["y_2d"] = XY[:, 0], XY[:, 1]

    log("Pixel-space baseline (eigen-images)...")
    P, eig_figs = eigen_images(df, figdir, args.seed)
    XYp, _ = project_2d(P, args.seed)

    # ---- results table
    first = ["image_name", "dataset", "person_probability", "cluster", "has_person", "split", "subfolder", "group",
             "n_persons_detected", "top_person_box_area", "similarity_to_cluster_center",
             "nn_sim_other_dataset", "nn_other_dataset_image", "x_2d", "y_2d"]
    df = df[first + [c for c in df.columns if c not in first]]
    df.to_csv(outdir / "results.csv", index=False)
    log(f"Wrote {outdir / 'results.csv'}")

    cs = df.groupby("cluster").agg(n_images=("image_name", "size"),
                                   mean_person_probability=("person_probability", "mean"),
                                   median_sim_to_other_dataset=("nn_sim_other_dataset", "median"))
    ct = pd.crosstab(df.cluster, df.group)
    cs["majority_group"] = ct.idxmax(1)
    cs["purity"] = ct.max(1) / ct.sum(1)
    cs = cs.join(pd.crosstab(df.cluster, df.group, normalize="index").mul(100).round(1).add_prefix("% "))
    cs["representative_images"] = [
        ", ".join(df.loc[df.cluster == c].nlargest(3, "similarity_to_cluster_center").image_name) for c in cs.index]
    cs.to_csv(outdir / "cluster_summary.csv")

    # ---- 4. figures
    gcol = group_colors(df.group.unique())
    figs = []
    figs += fig_embedding_maps(df, figdir, method, gcol)
    figs += fig_maps_extra(df, XYp, figdir, gcol, method)
    figs += fig_probability(df, figdir, gcol)
    roc_figs, det_metrics = fig_detection_roc(df, E, P, figdir, args.seed)
    figs += roc_figs
    figs += fig_cluster_composition(df, figdir, gcol)
    stat_figs, clu_metrics = fig_cluster_stats(df, figdir)
    figs += stat_figs
    figs += fig_cluster_examples(df, E, centroids, figdir)
    figs += fig_montages(df, figdir)
    figs += fig_similarity(df, E, centroids, figdir, args.seed)
    figs += fig_choose_k(scores, k, figdir)
    figs += eig_figs
    figs += attribute_analysis(df, figdir, args.seed)
    if not args.skip_explanations:
        figs += run_explanations(df, args, yolo, ydev, dino, device, figdir, outdir)

    with open(outdir / "detection_metrics.json", "w") as f:
        json.dump(det_metrics, f, indent=1)
    with open(outdir / "clustering_metrics.json", "w") as f:
        json.dump(clu_metrics, f, indent=1)
    log("Detection: " + json.dumps(det_metrics, indent=1))
    log("Clustering: " + json.dumps(clu_metrics, indent=1))

    figs.sort(key=lambda t: t[0])  # report follows the figure numbering
    write_report(outdir, figs, df, cs, k, method,
                 metrics={"Detection quality (YOLO vs ground truth)": det_metrics,
                          "Clusters vs dataset labels": clu_metrics})
    log(f"Done. Open {outdir / 'report.html'} (figures in {figdir})")


if __name__ == "__main__":
    main()