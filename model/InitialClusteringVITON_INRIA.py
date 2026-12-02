"""
cluster_viton_inria.py  (YOLO + property clustering, VITON-HD + INRIA)

The VITON/INRIA counterpart to the LFW clustering script. It runs YOLO person
detection on both datasets, measures simple image properties, then clusters the
images by those properties (HDBSCAN) and shows which clusters YOLO finds hard.

  YOLO -> person confidence 0-1   (below YOLO_FAIL = "missed")
  clusters -> groups of images with similar brightness / contrast / blur / colour

Data sources
  INRIA   : downloaded automatically from Hugging Face (needs internet the first time)
  VITON-HD: a local folder inside DATA_DIR that contains test/image (or train/image).
            image/ = people, cloth/ = garments only (no person).

Run:  python cluster_viton_inria.py
Outputs (CSV + PNG) go in outputs_viton_inria/. Scored images are cached, so
re-runs skip them.
"""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from ultralytics import YOLO
from sklearn.cluster import HDBSCAN
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# ------------------------------------------------------------------ settings
BASE = Path(__file__).parent
DATA_DIR = Path(r"C:\Users\ishmi\OneDrive\Desktop\data")   # VITON-HD (test/ train/) + inria_person live here
OUT_DIR = BASE / "outputs_viton_inria"
INRIA_HF_NAME = "marcelarosalesj/inria-person"
DATASETS = "both"                 # "inria", "viton", or "both"
MAX_PER_SOURCE = None              # images per source (INRIA / VITON people / VITON clothing).
#                                   500 is a fast, representative run; set None to use EVERYTHING (slow).
SHOW_PLOTS = True

YOLO_FAIL = 0.25                  # YOLO person confidence below this = "missed"
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
PROPS = ["brightness", "contrast", "blur", "saturation"]
SEED = 0

OUT_DIR.mkdir(exist_ok=True)
SCORES_CSV = OUT_DIR / "scores.csv"


# ------------------------------------------------------------------ loading
def _sample(items, n, seed):
    if not n or n >= len(items):
        return items
    idx = np.random.default_rng(seed).choice(len(items), n, replace=False)
    return [items[i] for i in sorted(idx)]


def list_inria(data_dir, n):
    """Return [(path, 'INRIA', 'people')]. Uses the inria_person folder you already have;
    only downloads from Hugging Face if that folder is empty."""
    export = Path(data_dir) / "inria_person"
    export.mkdir(parents=True, exist_ok=True)
    existing = sorted(export.glob("*.jpg"))
    if existing:
        print(f"  INRIA: using {len(existing)} images already in {export}")
        return [(str(p), "INRIA", "people") for p in _sample(existing, n, SEED)]
    rows = []
    try:
        from datasets import load_dataset
        dsd = load_dataset(INRIA_HF_NAME)
        everything = [(split, i) for split, ds in dsd.items() for i in range(len(ds))]
        for split, i in _sample(everything, n, SEED):
            path = export / f"inria_{split}_{i:05d}.jpg"
            if not path.exists():
                item = dsd[split][i]
                img = item.get("image") if item.get("image") is not None else item.get("img")
                if img is None:
                    continue
                img.convert("RGB").save(path, quality=95)
            rows.append((str(path), "INRIA", "people"))
    except Exception as e:
        print(f"  Could not fetch INRIA from Hugging Face ({e}); using what's in {export}")
        files = [p for p in export.glob("*.jpg")]
        rows = [(str(p), "INRIA", "people") for p in _sample(files, n, SEED)]
    return rows


def find_viton_dir(data_dir, max_depth=3):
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


def list_viton(data_dir, n):
    """Return [(path, 'VITON-HD', group)] where group is 'people' or 'clothing'."""
    viton = find_viton_dir(data_dir)
    if viton is None:
        print(f"  No VITON-HD folder (with test/image or train/image) under {data_dir}")
        return []
    print(f"  VITON-HD at {viton}")
    rows = []
    for folder, group in (("image", "people"), ("cloth", "clothing")):
        files = [(split, p) for split in ("test", "train")
                 if (viton / split / folder).is_dir()
                 for p in sorted((viton / split / folder).iterdir())
                 if p.suffix.lower() in IMAGE_EXTENSIONS]
        rows += [(str(p), "VITON-HD", group) for _, p in _sample(files, n, SEED)]
    return rows


def list_images(data_dir, n):
    print(f"Collecting images (datasets: {DATASETS})...")
    items = []
    if DATASETS in ("inria", "both"):
        items += list_inria(data_dir, n)
    if DATASETS in ("viton", "both"):
        items += list_viton(data_dir, n)
    if not items:
        raise SystemExit("No images found. Check DATA_DIR, DATASETS, and that VITON-HD is inside DATA_DIR.")
    for ds in ("INRIA", "VITON-HD"):
        c = sum(1 for _, d, _ in items if d == ds)
        if c:
            print(f"  {ds}: {c} images")
    return items


def image_properties(bgr):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    return {"brightness": float(gray.mean()), "contrast": float(gray.std()),
            "blur": float(cv2.Laplacian(gray, cv2.CV_64F).var()),       # LOW = blurrier
            "saturation": float(hsv[..., 1].mean())}


# ------------------------------------------------------------------ scoring
def score_images(items):
    done = pd.read_csv(SCORES_CSV) if SCORES_CSV.exists() else pd.DataFrame()
    done_paths = set(done["path"]) if len(done) else set()
    todo = [it for it in items if it[0] not in done_paths]
    print(f"{len(items) - len(todo)} already scored, {len(todo)} to score")

    if todo:
        yolo = YOLO("yolov8n.pt")        # downloads on first run
        rows = []
        for i, (path, dataset, group) in enumerate(todo, 1):
            bgr = cv2.imread(path)
            if bgr is None:
                print(f"  could not read {path}")
                continue
            r = yolo(bgr, classes=[0], verbose=False)[0]
            yolo_conf = float(r.boxes.conf.max()) if len(r.boxes) else 0.0
            rows.append({"path": path, "dataset": dataset, "group": group,
                         "yolo_conf": yolo_conf, **image_properties(bgr)})
            if len(rows) >= 100:
                done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
                rows = []
                done.to_csv(SCORES_CSV, index=False)
                print(f"  scored {i}/{len(todo)}")
        if rows:
            done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
        done.to_csv(SCORES_CSV, index=False)

    keep = {it[0] for it in items}
    df = done[done["path"].isin(keep)].reset_index(drop=True)
    df["yolo_miss"] = df["yolo_conf"] < YOLO_FAIL
    return df


# ------------------------------------------------------------------ clustering
def cluster(df):
    """Cluster ALL images by their properties, then report per-cluster detection."""
    X = df[PROPS].copy()
    X["blur"] = np.log1p(X["blur"])
    Xs = StandardScaler().fit_transform(X)
    df["cluster"] = HDBSCAN(min_cluster_size=max(10, len(df) // 25)).fit_predict(Xs)

    summary = df.groupby("cluster").agg(
        n=("path", "size"),
        share_inria=("dataset", lambda s: (s == "INRIA").mean()),
        share_clothing=("group", lambda s: (s == "clothing").mean()),
        mean_conf=("yolo_conf", "mean"),
        miss_rate=("yolo_miss", "mean"),
        **{p: (p, "mean") for p in PROPS})
    summary.to_csv(OUT_DIR / "cluster_summary.csv")
    df.to_csv(OUT_DIR / "clustered.csv", index=False)
    print("\nClusters (-1 = didn't fit any group):")
    print(summary.round(2).to_string())
    return df, Xs


# ------------------------------------------------------------------ plots
def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT_DIR / name, dpi=120)
    print(f"  saved outputs_viton_inria/{name}")
    if not SHOW_PLOTS:
        plt.close(fig)


def plot_scores_by_dataset(df):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for ds, color in [("INRIA", "#2a78d6"), ("VITON-HD", "#eb6834")]:
        sub = df[df.dataset == ds]
        if len(sub):
            ax.hist(sub.yolo_conf, bins=40, histtype="step", lw=2, color=color, label=ds)
    ax.axvline(YOLO_FAIL, color="red", ls="--", label=f"fail threshold ({YOLO_FAIL})")
    ax.set(title="1. YOLO person confidence by dataset", xlabel="YOLO person confidence",
           ylabel="number of images")
    ax.legend()
    save(fig, "1_scores_by_dataset.png")


def plot_property_effects(df):
    people = df[df.group == "people"]
    fig, axes = plt.subplots(1, len(PROPS), figsize=(4 * len(PROPS), 4), sharey=True)
    for ax, prop in zip(axes, PROPS):
        for ds, color in [("INRIA", "#2a78d6"), ("VITON-HD", "#eb6834")]:
            sub = people[people.dataset == ds]
            if sub[prop].nunique() < 6:
                continue
            bins = pd.qcut(sub[prop], q=6, duplicates="drop")
            rate = sub.groupby(bins, observed=True)["yolo_miss"].mean() * 100
            ax.plot([b.mid for b in rate.index], rate.values, marker="o", color=color, label=ds)
        ax.set_title(prop + (" (low = blurry)" if prop == "blur" else ""))
        ax.set_xlabel(prop)
        if prop == "blur":
            ax.set_xscale("log")
    axes[0].set_ylabel("% of people images YOLO missed")
    axes[0].legend()
    fig.suptitle("2. What makes YOLO miss a person? (per dataset; lines up = that trait hurts)")
    save(fig, "2_property_effects.png")


def plot_clusters(df, Xs):
    xy = PCA(n_components=2).fit_transform(Xs)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 6))
    for c in sorted(df["cluster"].unique()):
        m = (df["cluster"] == c).to_numpy()
        a1.scatter(xy[m, 0], xy[m, 1], s=10, label=f"group {c}" if c >= 0 else "no group",
                   c="lightgray" if c < 0 else None)
    a1.set(title="3. Images grouped by brightness / contrast / blur / colour", xlabel="PCA 1", ylabel="PCA 2")
    a1.legend(fontsize=7)
    sc = a2.scatter(xy[:, 0], xy[:, 1], s=10, c=df.yolo_conf, cmap="RdYlGn", vmin=0, vmax=1)
    fig.colorbar(sc, ax=a2, label="YOLO person confidence")
    a2.set(title="Same map, coloured by YOLO confidence (red = missed)", xlabel="PCA 1", ylabel="PCA 2")
    save(fig, "3_clusters.png")


def plot_cluster_examples(df, n=6):
    groups = [c for c in sorted(df["cluster"].unique()) if c >= 0][:6]
    if not groups:
        print("  no clusters to show examples for")
        return
    fig, axes = plt.subplots(len(groups), n, figsize=(2.2 * n, 2.4 * len(groups)), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for r, c in enumerate(groups):
        ex = df[df["cluster"] == c].head(n)
        for k, (_, row) in enumerate(ex.iterrows()):
            img = cv2.imread(row["path"])
            if img is not None:
                axes[r, k].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                axes[r, k].set_title(f"g{c} conf{row.yolo_conf:.2f}", fontsize=7)
    fig.suptitle("4. Example images from each cluster")
    save(fig, "4_cluster_examples.png")


# ------------------------------------------------------------------ main
if __name__ == "__main__":
    items = list_images(DATA_DIR, MAX_PER_SOURCE)
    df = score_images(items)

    print("\nSummary")
    for ds in ("INRIA", "VITON-HD"):
        sub = df[df.dataset == ds]
        if len(sub):
            print(f"  {ds}: {len(sub)} images, YOLO missed the person in {sub.yolo_miss.mean():.1%}")

    df, Xs = cluster(df)

    print("\nMaking charts...")
    plot_scores_by_dataset(df)
    plot_property_effects(df)
    plot_clusters(df, Xs)
    plot_cluster_examples(df)

    if SHOW_PLOTS:
        plt.show()