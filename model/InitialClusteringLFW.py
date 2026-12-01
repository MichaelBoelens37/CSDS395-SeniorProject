"""
(YOLO person-detection on LFW Dataset)

Finds which LFW images are hardest for YOLO to detect a person in, then groups
those failures by image properties to show WHY they fail.

  YOLO -> detects the "person" in the image   (score: confidence 0-1)

Run from VS Code's terminal: InitialClusteringLFW.py 
Everything is saved in the outputs/ folder (CSV files + PNG charts).
Already-scored images are skipped on re-runs, so you can keep adding data.
"""

from pathlib import Path
import random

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
OUT_DIR = BASE / "outputs"
MAX_IMAGES = None                 # set to e.g. 50 for a quick test; None = all ~13k
SHOW_PLOTS = True                 # False = only save the PNGs, don't pop up windows

YOLO_FAIL = 0.50                  # YOLO person confidence below this = "missed"
SEED = 0

OUT_DIR.mkdir(exist_ok=True)
SCORES_CSV = OUT_DIR / "scores.csv"
PROPS = ["brightness", "contrast", "blur", "saturation"]


# ------------------------------------------------------------------ loading
def get_data_dir():
    """Download the LFW dataset from Kaggle and return the lfw-deepfunneled folder.
    Downloads once, then loads from the local cache on later runs."""
    import kagglehub
    path = Path(kagglehub.dataset_download("jessicali9530/lfw-dataset"))
    print(f"Dataset at: {path}")
    # The dataset ships the images twice (deep-funneled and funneled). Use only the
    # deep-funneled copy, otherwise every person is counted twice.
    for d in path.rglob("lfw-deepfunneled"):
        if d.is_dir():
            return d
    print("  (no 'lfw-deepfunneled' subfolder found; using the download root)")
    return path

def get_data_dir():
    """Download the LFW dataset from Kaggle and return the lfw-deepfunneled folder.
    Downloads once, then loads from the local cache on later runs."""
    import kagglehub
    path = Path(kagglehub.dataset_download("jessicali9530/lfw-dataset"))
    print(f"Dataset at: {path}")
    # The dataset ships the images twice (deep-funneled and funneled). Use only the
    # deep-funneled copy, otherwise every person is counted twice.
    for d in path.rglob("lfw-deepfunneled"):
        if d.is_dir():
            return d
    print("  (no 'lfw-deepfunneled' subfolder found; using the download root)")
    return path

def list_images(root, max_images):
    """Return [(path, person_name)], one folder per person (LFW layout)."""
    files = sorted(root.rglob("*.jpg"))
    if not files:
        raise SystemExit(f"No .jpg files found under {root.resolve()}\n"
                         "-> Extract the zip and put the lfw-deepfunneled folder inside data/")
    by_person = {}
    for f in files:
        by_person.setdefault(f.parent.name, []).append(f)

    people = list(by_person)
    random.Random(SEED).shuffle(people)

    chosen = []
    for p in people:
        chosen += [(str(f), p) for f in by_person[p]]
        if max_images and len(chosen) >= max_images:
            break
    print(f"Found {len(files)} images of {len(by_person)} people; using {len(chosen)}")
    return chosen


def image_properties(bgr):
    """Simple measurable traits we can later blame failures on."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    return {
        "brightness": float(gray.mean()),                           # 0 dark .. 255 bright
        "contrast": float(gray.std()),
        "blur": float(cv2.Laplacian(gray, cv2.CV_64F).var()),       # LOW = blurrier
        "saturation": float(hsv[..., 1].mean()),                    # ~0 = black & white
    }


# ------------------------------------------------------------------ scoring
def score_images(items):
    """Run YOLO on every image not already in outputs/scores.csv."""
    done = pd.read_csv(SCORES_CSV) if SCORES_CSV.exists() else pd.DataFrame()
    done_paths = set(done["path"]) if len(done) else set()
    todo = [(p, n) for p, n in items if p not in done_paths]
    print(f"{len(items) - len(todo)} already scored, {len(todo)} to score")

    if todo:
        # Model weights download automatically the first time (needs internet).
        yolo = YOLO("yolov8n.pt")

        rows = []
        for i, (path, person) in enumerate(todo, 1):
            bgr = cv2.imread(path)
            if bgr is None:
                print(f"  could not read {path}")
                continue

            # YOLO: is there a person? (class 0 = person)
            r = yolo(bgr, classes=[0], verbose=False)[0]
            yolo_conf = float(r.boxes.conf.max()) if len(r.boxes) else 0.0

            rows.append({"path": path, "person": person, "yolo_conf": yolo_conf,
                         **image_properties(bgr)})

            if len(rows) >= 100:                              # save as we go
                done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
                rows = []
                done.to_csv(SCORES_CSV, index=False)
                print(f"  scored {i}/{len(todo)}")

        if rows:
            done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
        done.to_csv(SCORES_CSV, index=False)

    keep = {p for p, _ in items}
    return done[done["path"].isin(keep)].reset_index(drop=True)


def add_flags(df):
    df["yolo_miss"] = df["yolo_conf"] < YOLO_FAIL
    return df


# ------------------------------------------------------------------ plots
def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT_DIR / name, dpi=120)
    print(f"  saved outputs/{name}")
    if not SHOW_PLOTS:
        plt.close(fig)


def plot_score_distribution(df):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(df["yolo_conf"].dropna(), bins=40, color="steelblue", edgecolor="white")
    ax.axvline(YOLO_FAIL, color="red", ls="--", label=f"fail threshold ({YOLO_FAIL})")
    ax.set_title("1. YOLO person confidence  (left of the red line = missed)")
    ax.set_xlabel("YOLO person confidence (higher = more confident)")
    ax.set_ylabel("number of images")
    ax.legend()
    save(fig, "1_score_distribution.png")


def plot_property_effects(df):
    fig, axes = plt.subplots(1, len(PROPS), figsize=(4 * len(PROPS), 4), sharey=True)
    for ax, prop in zip(axes, PROPS):
        bins = pd.qcut(df[prop], q=6, duplicates="drop")
        rate = df.groupby(bins, observed=True)["yolo_miss"].mean() * 100
        mids = [b.mid for b in rate.index]
        ax.plot(mids, rate.values, marker="o", color="#f2b134")
        ax.set_title(prop + (" (low = blurry)" if prop == "blur" else ""))
        ax.set_xlabel(prop)
        if prop == "blur":
            ax.set_xscale("log")
    axes[0].set_ylabel("% of images YOLO missed")
    fig.suptitle("2. What makes YOLO fail?  (lines going up = that trait hurts detection)")
    save(fig, "2_property_effects.png")


def plot_hardest(df, n=16):
    worst = df.dropna(subset=["yolo_conf"]).nsmallest(n, "yolo_conf")
    cols = 8
    rows = int(np.ceil(len(worst) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(2.2 * cols, 2.6 * rows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (_, row) in zip(axes.ravel(), worst.iterrows()):
        img = cv2.imread(row["path"])
        if img is not None:
            ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            ax.set_title(f"YOLO {row.yolo_conf:.2f}\n{row.person[:14]}", fontsize=8)
    fig.suptitle("3. The least detectable images for YOLO (lowest person confidence)")
    save(fig, "3_hardest_images.png")


def cluster_failures(df):
    fails = df[df["yolo_miss"]].copy()
    if len(fails) < 10:
        print("  fewer than 10 failures - skipping clustering (try more images)")
        return
    X = fails[PROPS].copy()
    X["blur"] = np.log1p(X["blur"])
    Xs = StandardScaler().fit_transform(X)

    fails["cluster"] = HDBSCAN(min_cluster_size=max(5, len(fails) // 20)).fit_predict(Xs)
    fails.to_csv(OUT_DIR / "failure_clusters.csv", index=False)

    print("\nFailure groups (average traits; -1 = didn't fit any group):")
    summary = fails.groupby("cluster").agg(
        n=("path", "size"), **{p: (p, "mean") for p in PROPS})
    print(summary.round(2).to_string())

    xy = PCA(n_components=2).fit_transform(Xs)
    fig, ax = plt.subplots(figsize=(7, 6))
    for c in sorted(fails["cluster"].unique()):
        m = (fails["cluster"] == c).to_numpy()
        ax.scatter(xy[m, 0], xy[m, 1], s=18, label=f"group {c}" if c >= 0 else "no group",
                   c="lightgray" if c < 0 else None)
    ax.set_xlabel("PCA 1")
    ax.set_ylabel("PCA 2")
    ax.set_title("4. YOLO failures grouped by brightness / contrast / blur / colour")
    ax.legend()
    save(fig, "4_failure_clusters.png")

    groups = [c for c in sorted(fails["cluster"].unique()) if c >= 0][:6]
    if groups:
        n = 6
        paths, titles = [], []
        for c in groups:
            ex = fails[fails["cluster"] == c].head(n)
            paths += ex["path"].tolist() + [None] * (n - len(ex))
            titles += [f"group {c}"] * n
        fig, axes = plt.subplots(len(groups), n, figsize=(2.2 * n, 2.4 * len(groups)), squeeze=False)
        for ax, p, t in zip(axes.ravel(), paths, titles):
            ax.axis("off")
            if p:
                img = cv2.imread(p)
                if img is not None:
                    ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                    ax.set_title(t, fontsize=8)
        fig.suptitle("5. Example images from each failure group")
        save(fig, "5_cluster_examples.png")


# ------------------------------------------------------------------ main
if __name__ == "__main__":
    items = list_images(get_data_dir(), MAX_IMAGES)
    df = add_flags(score_images(items))
    df.to_csv(OUT_DIR / "results_with_flags.csv", index=False)

    print("\nSummary")
    print(f"  images scored:          {len(df)}")
    print(f"  YOLO missed the person: {df.yolo_miss.mean():.1%}")

    print("\nMaking charts...")
    plot_score_distribution(df)
    plot_property_effects(df)
    plot_hardest(df)
    cluster_failures(df)

    if SHOW_PLOTS:
        plt.show()