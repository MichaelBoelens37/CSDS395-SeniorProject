"""
detect_vulnerability.py

Finds which LFW images are hardest for YOLO and FaceNet to detect/recognize,
then groups those failures by image properties to show WHY they fail.

  YOLO     -> detects the "person" in the image   (score: confidence 0-1)
  MTCNN    -> detects the face (FaceNet step 1)   (score: probability 0-1)
  FaceNet  -> recognizes who it is (step 2)       (score: similarity to the
              same person's other photos, + whether the closest photo in the
              whole dataset is the right person)

Run from VS Code's terminal:   python detect_vulnerability.py
Everything is saved in the outputs/ folder (CSV files + PNG charts).
Already-scored images are skipped on re-runs, so you can keep adding data.
"""

from pathlib import Path
import random

import cv2
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from PIL import Image
from ultralytics import YOLO
from facenet_pytorch import MTCNN, InceptionResnetV1
from sklearn.cluster import HDBSCAN
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# ------------------------------------------------------------------ settings
BASE = Path(__file__).parent
DATA_DIR = BASE / "data"          # put the extracted lfw-deepfunneled folder in here
OUT_DIR = BASE / "outputs"
MAX_IMAGES = 500                  # small test run first; set to None for all ~13k
SHOW_PLOTS = True                 # False = only save the PNGs, don't pop up windows

YOLO_FAIL = 0.50                  # YOLO person confidence below this = "missed"
MTCNN_FAIL = 0.90                 # MTCNN face probability below this = "missed"
FACENET_FAIL = 0.50               # similarity to own identity below this = "misrecognized"
SEED = 0

OUT_DIR.mkdir(exist_ok=True)
SCORES_CSV = OUT_DIR / "scores.csv"
EMB_FILE = OUT_DIR / "embeddings.npz"
PROPS = ["brightness", "contrast", "blur", "face_frac", "saturation"]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ------------------------------------------------------------------ loading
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
    people.sort(key=lambda p: len(by_person[p]) < 2)   # people with 2+ photos first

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
def save_progress(df, emb):
    df.to_csv(SCORES_CSV, index=False)
    if emb:
        np.savez(EMB_FILE, paths=np.array(list(emb)), embs=np.stack(list(emb.values())))


def score_images(items):
    """Run YOLO + MTCNN + FaceNet on every image not already in outputs/scores.csv."""
    done = pd.read_csv(SCORES_CSV) if SCORES_CSV.exists() else pd.DataFrame()
    emb = {}
    if EMB_FILE.exists():
        d = np.load(EMB_FILE)
        emb = dict(zip(d["paths"], d["embs"]))

    done_paths = set(done["path"]) if len(done) else set()
    todo = [(p, n) for p, n in items if p not in done_paths]
    print(f"{len(items) - len(todo)} already scored, {len(todo)} to score (device: {DEVICE})")

    if todo:
        # Model weights download automatically the first time (needs internet).
        yolo = YOLO("yolov8n.pt")
        mtcnn = MTCNN(image_size=160, margin=14, keep_all=False, device=DEVICE)
        facenet = InceptionResnetV1(pretrained="vggface2").eval().to(DEVICE)

        rows = []
        for i, (path, person) in enumerate(todo, 1):
            bgr = cv2.imread(path)
            if bgr is None:
                print(f"  could not read {path}")
                continue
            h, w = bgr.shape[:2]

            # 1) YOLO: is there a person? (class 0 = person)
            r = yolo(bgr, classes=[0], verbose=False)[0]
            yolo_conf = float(r.boxes.conf.max()) if len(r.boxes) else 0.0

            # 2) MTCNN: is there a face?  3) FaceNet: embed it
            pil = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            boxes, probs = mtcnn.detect(pil)
            mtcnn_prob, face_frac = 0.0, 0.0
            if boxes is not None:
                areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
                k = int(areas.argmax())                       # largest face
                mtcnn_prob = float(probs[k])
                face_frac = float(areas[k] / (w * h))         # how much of the image is face
                face = mtcnn.extract(pil, boxes[[k]], None)
                with torch.no_grad():
                    e = facenet(face.unsqueeze(0).to(DEVICE))[0].cpu().numpy()
                emb[path] = e / np.linalg.norm(e)

            rows.append({"path": path, "person": person, "yolo_conf": yolo_conf,
                         "mtcnn_prob": mtcnn_prob, "face_frac": face_frac,
                         **image_properties(bgr)})

            if len(rows) >= 100:                              # save as we go
                done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
                rows = []
                save_progress(done, emb)
                print(f"  scored {i}/{len(todo)}")

        if rows:
            done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
        save_progress(done, emb)

    keep = {p for p, _ in items}
    return done[done["path"].isin(keep)].reset_index(drop=True), emb


def score_recognition(df, emb):
    """How well does FaceNet recognize each face it found?"""
    df["facenet_sim"] = np.nan
    df["nn_correct"] = np.nan
    sub = df[df["path"].isin(set(emb))]
    if len(sub) < 2:
        return df

    names = sub["person"].to_numpy()
    E = np.stack([emb[p] for p in sub["path"]]).astype(np.float32)

    # (a) similarity to the average of the SAME person's other photos
    sims = np.full(len(E), np.nan)
    for name in np.unique(names):
        idx = np.where(names == name)[0]
        if len(idx) < 2:
            continue
        total = E[idx].sum(0)
        for j in idx:
            c = total - E[j]
            sims[j] = float(E[j] @ (c / np.linalg.norm(c)))

    # (b) is the most similar photo in the whole set the same person? (chunked for memory)
    counts = pd.Series(names).value_counts()
    has_pair = pd.Series(names).map(counts).to_numpy() >= 2
    nn = np.full(len(E), np.nan)
    for s in range(0, len(E), 1000):
        S = E[s:s + 1000] @ E.T
        r = np.arange(S.shape[0])
        S[r, s + r] = -np.inf                                 # ignore itself
        nn[s:s + 1000] = names[S.argmax(1)] == names[s:s + 1000]
    nn[~has_pair] = np.nan

    df.loc[sub.index, "facenet_sim"] = sims
    df.loc[sub.index, "nn_correct"] = nn
    return df


def add_flags(df):
    df["yolo_miss"] = df["yolo_conf"] < YOLO_FAIL
    df["mtcnn_miss"] = df["mtcnn_prob"] < MTCNN_FAIL
    df["facenet_miss"] = (df["facenet_sim"] < FACENET_FAIL) | (df["nn_correct"] == 0)
    df["face_miss"] = df["mtcnn_miss"] | df["facenet_miss"]   # whole FaceNet pipeline
    return df


# ------------------------------------------------------------------ plots
def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT_DIR / name, dpi=120)
    print(f"  saved outputs/{name}")
    if not SHOW_PLOTS:
        plt.close(fig)


def plot_score_distributions(df):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    specs = [("yolo_conf", YOLO_FAIL, "YOLO person confidence"),
             ("mtcnn_prob", MTCNN_FAIL, "MTCNN face probability"),
             ("facenet_sim", FACENET_FAIL, "FaceNet similarity to own identity")]
    for ax, (col, thr, title) in zip(axes, specs):
        ax.hist(df[col].dropna(), bins=40, color="steelblue", edgecolor="white")
        ax.axvline(thr, color="red", ls="--", label=f"fail threshold ({thr})")
        ax.set_title(title)
        ax.set_xlabel("score (higher = more confident)")
        ax.set_ylabel("number of images")
        ax.legend()
    fig.suptitle("1. How confident is each model?  (left of the red line = failure)")
    save(fig, "1_score_distributions.png")


def plot_failure_overlap(df):
    groups = {
        "Neither missed": (~df.yolo_miss & ~df.face_miss).sum(),
        "Only YOLO missed": (df.yolo_miss & ~df.face_miss).sum(),
        "Only FaceNet missed": (~df.yolo_miss & df.face_miss).sum(),
        "BOTH missed": (df.yolo_miss & df.face_miss).sum(),
    }
    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.bar(groups.keys(), groups.values(),
                  color=["#9bbf85", "#f2b134", "#5aa9e6", "#e5504f"])
    ax.bar_label(bars)
    ax.set_ylabel("number of images")
    ax.set_title("2. Which images fool which model?  (red = least detectable overall)")
    save(fig, "2_failure_overlap.png")


def plot_yolo_vs_face(df):
    fig, ax = plt.subplots(figsize=(7, 6))
    no_sim = df["facenet_sim"].isna()
    ax.scatter(df.loc[no_sim, "yolo_conf"], df.loc[no_sim, "mtcnn_prob"],
               c="lightgray", s=12, label="FaceNet couldn't score")
    sc = ax.scatter(df.loc[~no_sim, "yolo_conf"], df.loc[~no_sim, "mtcnn_prob"],
                    c=df.loc[~no_sim, "facenet_sim"], cmap="RdYlGn", s=14, vmin=0, vmax=1)
    fig.colorbar(sc, label="FaceNet similarity (red = misrecognized)")
    ax.axvline(YOLO_FAIL, color="gray", ls="--")
    ax.axhline(MTCNN_FAIL, color="gray", ls="--")
    ax.set_xlabel("YOLO person confidence")
    ax.set_ylabel("MTCNN face probability")
    ax.set_title("3. Every image: bottom-left + red = hardest for all models")
    ax.legend(loc="lower right")
    save(fig, "3_yolo_vs_facenet.png")


def plot_property_effects(df):
    fig, axes = plt.subplots(1, len(PROPS), figsize=(4 * len(PROPS), 4), sharey=True)
    for ax, prop in zip(axes, PROPS):
        bins = pd.qcut(df[prop], q=6, duplicates="drop")
        for flag, label, color in [("yolo_miss", "YOLO", "#f2b134"),
                                   ("mtcnn_miss", "MTCNN", "#5aa9e6"),
                                   ("facenet_miss", "FaceNet recog.", "#e5504f")]:
            rate = df.groupby(bins, observed=True)[flag].mean() * 100
            mids = [b.mid for b in rate.index]
            ax.plot(mids, rate.values, marker="o", label=label, color=color)
        ax.set_title(prop + (" (low = blurry)" if prop == "blur" else ""))
        ax.set_xlabel(prop)
        if prop == "blur":
            ax.set_xscale("log")
    axes[0].set_ylabel("% of images missed")
    axes[0].legend()
    fig.suptitle("4. What makes the models fail?  (lines going up = that trait hurts)")
    save(fig, "4_property_effects.png")


def plot_hardest(df, n=8):
    paths, titles = [], []
    for col, label in [("yolo_conf", "YOLO"), ("mtcnn_prob", "MTCNN"), ("facenet_sim", "FaceNet")]:
        worst = df.dropna(subset=[col]).nsmallest(n, col)
        paths += worst["path"].tolist() + [None] * (n - len(worst))
        titles += [f"{label} {v:.2f}\n{p[:14]}" for v, p in zip(worst[col], worst["person"])]
        titles += [""] * (n - len(worst))
    fig, axes = plt.subplots(3, n, figsize=(2.2 * n, 8))
    for ax, p, t in zip(axes.ravel(), paths, titles):
        ax.axis("off")
        if p:
            ax.imshow(cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB))
            ax.set_title(t, fontsize=8)
    for ax, label in zip(axes[:, 0], ["YOLO", "MTCNN", "FaceNet"]):
        ax.text(-0.15, 0.5, label, transform=ax.transAxes, rotation=90,
                va="center", ha="right", fontsize=12, weight="bold")
    fig.suptitle("5. The least detectable images for each model (lowest scores)")
    save(fig, "5_hardest_images.png")


def cluster_failures(df):
    fails = df[df["yolo_miss"] | df["face_miss"]].copy()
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
        n=("path", "size"), yolo_miss=("yolo_miss", "mean"), face_miss=("face_miss", "mean"),
        **{p: (p, "mean") for p in PROPS})
    print(summary.round(2).to_string())

    xy = PCA(n_components=2).fit_transform(Xs)
    fig, ax = plt.subplots(figsize=(7, 6))
    for c in sorted(fails["cluster"].unique()):
        m = (fails["cluster"] == c).to_numpy()
        ax.scatter(xy[m, 0], xy[m, 1], s=18, label=f"group {c}" if c >= 0 else "no group",
                   c="lightgray" if c < 0 else None)
    ax.set_xlabel("PCA 1")
    ax.set_ylabel("PCA 2")
    ax.set_title("6. Failed images grouped by brightness / contrast / blur / face size / color")
    ax.legend()
    save(fig, "6_failure_clusters.png")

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
                ax.imshow(cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB))
                ax.set_title(t, fontsize=8)
        fig.suptitle("7. Example images from each failure group")
        save(fig, "7_cluster_examples.png")


# ------------------------------------------------------------------ main
if __name__ == "__main__":
    items = list_images(DATA_DIR, MAX_IMAGES)
    df, emb = score_images(items)
    df = add_flags(score_recognition(df, emb))
    df.to_csv(OUT_DIR / "results_with_flags.csv", index=False)

    print("\nSummary")
    print(f"  images scored:            {len(df)}")
    print(f"  YOLO missed the person:   {df.yolo_miss.mean():.1%}")
    print(f"  MTCNN missed the face:    {df.mtcnn_miss.mean():.1%}")
    print(f"  FaceNet misrecognized:    {df.facenet_miss.mean():.1%}")
    print(f"  missed by BOTH pipelines: {(df.yolo_miss & df.face_miss).mean():.1%}")

    print("\nMaking charts...")
    plot_score_distributions(df)
    plot_failure_overlap(df)
    plot_yolo_vs_face(df)
    plot_property_effects(df)
    plot_hardest(df)
    cluster_failures(df)

    if SHOW_PLOTS:
        plt.show()