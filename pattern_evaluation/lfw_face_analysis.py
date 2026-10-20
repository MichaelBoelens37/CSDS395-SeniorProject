"""
LFW face clustering + "what makes a face easy/hard to recognize" analysis.

Pipeline (each stage writes figures/CSVs into --out):
  1. EMBED      MTCNN detects + crops each face, FaceNet (InceptionResnetV1,
                VGGFace2 weights) maps it to a 512-d unit vector. Image-quality
                and pose attributes are measured at the same time.
  2. VERIFY     Standard LFW protocol on pairs.txt (10-fold accuracy, ROC).
                Also gives us a principled distance threshold for clustering.
  3. EIGENFACES Pixel-space SVD/PCA baseline (Brunton & Kutz, Ch. 1).
  4. CLUSTER    Agglomerative (average linkage, cosine) cut at that threshold,
                or HDBSCAN. Number of clusters is NOT given to the algorithm.
  5. EVALUATE   Compare clusters to true names: ARI, NMI, homogeneity,
                completeness, pairwise precision/recall, per-cluster purity.
  6. VISUALIZE  UMAP maps, thumbnail map, cluster montages, failure montages.
  7. DIFFICULTY Per-image genuine vs nearest-impostor similarity ("margin"),
                then relate margin to pose, blur, lighting, size, color...
  8. OCCLUSION  Slide a grey patch over faces and measure how much the
                identity similarity drops -> which facial regions matter.

Usage:
  python lfw_face_analysis.py --lfw ./lfw --pairs ./pairs.txt --out results
  python lfw_face_analysis.py --lfw ./lfw --max-people 300   # quick test run
"""
import argparse
import glob
import json
import math
import os

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

ATTRS = ["abs_yaw", "abs_roll", "pitch", "face_width", "brightness", "contrast",
         "sharpness_log", "saturation", "light_asym", "det_prob"]
FALLBACK_BOX = np.array([68, 68, 182, 182], dtype=np.float32)  # LFW faces are centred


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def savefig(fig, out, name):
    path = os.path.join(out, name)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {path}")


def list_images(lfw_dir, min_images=1, max_people=None, seed=0):
    paths = sorted(glob.glob(os.path.join(lfw_dir, "*", "*.jpg")))
    if not paths:
        raise SystemExit(f"No images found under {lfw_dir}/<name>/*.jpg")
    df = pd.DataFrame({"path": paths,
                       "name": [os.path.basename(os.path.dirname(p)) for p in paths]})
    df["img_num"] = [int(os.path.splitext(os.path.basename(p))[0].rsplit("_", 1)[1])
                     for p in df.path]
    df["n_imgs_person"] = df.name.map(df.name.value_counts())
    df = df[df.n_imgs_person >= min_images]
    if max_people:
        rng = np.random.default_rng(seed)
        names = df.name.unique()
        keep = rng.choice(names, size=min(max_people, len(names)), replace=False)
        df = df[df.name.isin(keep)]
    return df.reset_index(drop=True)


def pick_center_face(boxes, probs, points, img_size=250):
    """LFW's labelled person is the face nearest the image centre."""
    if boxes is None:
        return None, None, None
    # batched MTCNN returns object-dtype arrays; convert to real floats
    boxes = np.asarray(boxes.tolist(), dtype=np.float32).reshape(-1, 4)
    probs = np.asarray(probs.tolist(), dtype=np.float32).ravel()
    points = np.asarray(points.tolist(), dtype=np.float32).reshape(-1, 5, 2)
    centres = (boxes[:, :2] + boxes[:, 2:]) / 2
    i = int(np.argmin(np.linalg.norm(centres - img_size / 2, axis=1)))
    return boxes[i], probs[i], points[i]


def image_attributes(rgb, box, lm):
    """Simple, interpretable measurements of the face region."""
    h, w = rgb.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    face = rgb[y1:y2, x1:x2]
    gray = cv2.cvtColor(face, cv2.COLOR_RGB2GRAY).astype(np.float32)
    hsv = cv2.cvtColor(face, cv2.COLOR_RGB2HSV)
    half = gray.shape[1] // 2
    a = dict(
        face_width=x2 - x1,                                   # resolution of the face
        brightness=gray.mean(),                               # exposure
        contrast=gray.std(),
        sharpness_log=np.log1p(cv2.Laplacian(gray, cv2.CV_32F).var()),  # blur
        saturation=hsv[..., 1].mean(),                        # ~0 => black & white photo
        light_asym=abs(gray[:, :half].mean() - gray[:, half:].mean()) / (gray.mean() + 1e-6),
    )
    if lm is not None and np.all(np.isfinite(lm)):
        le, re, nose, ml, mr = lm                              # MTCNN 5 landmarks
        eye_mid, mouth_mid = (le + re) / 2, (ml + mr) / 2
        iod = np.linalg.norm(re - le) + 1e-6
        a["yaw"] = (nose[0] - eye_mid[0]) / iod               # left/right head turn proxy
        a["roll"] = np.degrees(np.arctan2(re[1] - le[1], re[0] - le[0]))  # head tilt
        a["pitch"] = (nose[1] - eye_mid[1]) / (mouth_mid[1] - eye_mid[1] + 1e-6)  # up/down proxy
    else:
        a["yaw"] = a["roll"] = a["pitch"] = np.nan
    a["abs_yaw"], a["abs_roll"] = abs(a["yaw"]), abs(a["roll"])
    return a


def load_models(device):
    from facenet_pytorch import MTCNN, InceptionResnetV1
    mtcnn = MTCNN(image_size=160, margin=20, device=device)
    model = InceptionResnetV1(pretrained="vggface2").eval().to(device)
    return mtcnn, model


def aligned_tensor(img, box):
    from facenet_pytorch import extract_face, fixed_image_standardization
    return fixed_image_standardization(extract_face(img, box, image_size=160, margin=20))


# ----------------------------------------------------------------------------
# 1. embeddings + attributes
# ----------------------------------------------------------------------------
def compute_embeddings(df, out, device, batch=32):
    cache_npz, cache_csv = os.path.join(out, "embeddings.npz"), os.path.join(out, "images.csv")
    if os.path.exists(cache_npz) and os.path.exists(cache_csv):
        z = np.load(cache_npz, allow_pickle=True)
        if list(z["paths"]) == list(df.path):
            print("Loaded cached embeddings")
            return pd.read_csv(cache_csv), z["emb"], z["boxes"]

    import torch
    mtcnn, model = load_models(device)
    embs, boxes, rows = [], [], []
    for s in tqdm(range(0, len(df), batch), desc="Detect + embed"):
        sub = df.iloc[s:s + batch]
        imgs = [Image.open(p).convert("RGB") for p in sub.path]
        b_all, p_all, l_all = mtcnn.detect(imgs, landmarks=True)
        faces = []
        for img, b, p, l in zip(imgs, b_all, p_all, l_all):
            box, prob, lm = pick_center_face(b, p, l, img.size[0])
            detected = box is not None
            if not detected:
                box, prob, lm = FALLBACK_BOX.copy(), 0.0, None
            faces.append(aligned_tensor(img, box))
            attrs = image_attributes(np.asarray(img), box, lm)
            attrs.update(detected=detected, det_prob=float(prob))
            rows.append(attrs)
            boxes.append(np.asarray(box, dtype=np.float32))
        with torch.no_grad():
            e = model(torch.stack(faces).to(device)).cpu().numpy()
        embs.append(e)
    emb = np.concatenate(embs).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    boxes = np.stack(boxes)
    df = pd.concat([df.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    np.savez(cache_npz, emb=emb, boxes=boxes, paths=np.array(df.path))
    df.to_csv(cache_csv, index=False)
    print(f"Faces detected in {df.detected.mean():.1%} of images")
    return df, emb, boxes


# ----------------------------------------------------------------------------
# 2. LFW verification protocol
# ----------------------------------------------------------------------------
def load_pairs(pairs_path, df):
    index = {(n, k): i for i, (n, k) in enumerate(zip(df.name, df.img_num))}
    # Works with both the original pairs.txt (whitespace, "10 300" header line)
    # and the Kaggle pairs.csv (comma separated, "name,imagenum1,imagenum2," header).
    with open(pairs_path) as f:
        lines = [[x for x in l.replace(",", " ").split()] for l in f if l.strip()]
    if lines[0][0].isdigit():
        _, n_per = map(int, lines[0][:2])
    else:
        n_per = 300                                  # Kaggle CSV: same order, 300 per block
    rows = []
    for k, t in enumerate(lines[1:]):
        fold = k // (2 * n_per)
        if len(t) == 3:
            a, b, same = (t[0], int(t[1])), (t[0], int(t[2])), 1
        else:
            a, b, same = (t[0], int(t[1])), (t[2], int(t[3])), 0
        if a in index and b in index:          # subset runs may drop some pairs
            rows.append((index[a], index[b], same, fold))
    return np.array(rows)


def verification(pairs, reps, out):
    """reps: dict name -> unit-norm representation. Returns best cosine-distance threshold."""
    from sklearn.metrics import roc_curve, auc
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    results, best_thr = {}, None
    for name, X in reps.items():
        sims = np.sum(X[pairs[:, 0]] * X[pairs[:, 1]], axis=1)
        same, folds = pairs[:, 2], pairs[:, 3]
        cands = np.unique(sims)
        accs = []
        for f in np.unique(folds):                       # 10-fold protocol
            tr, te = folds != f, folds == f
            tr_acc = [((sims[tr] >= c) == same[tr]).mean() for c in cands[::max(1, len(cands) // 400)]]
            thr = cands[::max(1, len(cands) // 400)][int(np.argmax(tr_acc))]
            accs.append(((sims[te] >= thr) == same[te]).mean())
        fpr, tpr, thr_roc = roc_curve(same, sims)
        results[name] = dict(acc_mean=float(np.mean(accs)), acc_std=float(np.std(accs)),
                             auc=float(auc(fpr, tpr)))
        ax2.plot(fpr, tpr, label=f"{name} (AUC {results[name]['auc']:.3f})")
        if name == "FaceNet":
            ax1.hist(sims[same == 1], bins=60, alpha=.6, label="same person")
            ax1.hist(sims[same == 0], bins=60, alpha=.6, label="different people")
            j = np.argmax(tpr - fpr)
            best_thr = 1 - thr_roc[j]                     # convert similarity -> cosine distance
            ax1.axvline(thr_roc[j], color="k", ls="--", label=f"threshold cos={thr_roc[j]:.2f}")
    ax1.set(title="FaceNet cosine similarity on LFW pairs", xlabel="cosine similarity")
    ax1.legend()
    ax2.plot([0, 1], [0, 1], "k:")
    ax2.set(title="ROC: deep embedding vs eigenfaces", xlabel="false positive rate",
            ylabel="true positive rate")
    ax2.legend()
    savefig(fig, out, "02_verification.png")
    print("Verification:", json.dumps(results, indent=1))
    json.dump(results, open(os.path.join(out, "verification.json"), "w"), indent=1)
    return best_thr


# ----------------------------------------------------------------------------
# 3. eigenfaces (Brunton & Kutz Ch. 1: SVD)
# ----------------------------------------------------------------------------
def eigenfaces(df, out, size=64, n_comp=150):
    from sklearn.decomposition import PCA
    X = np.stack([np.asarray(Image.open(p).convert("L").crop((62, 62, 188, 188))
                             .resize((size, size)), dtype=np.float32).ravel() / 255
                  for p in tqdm(df.path, desc="Eigenfaces")])
    pca = PCA(n_components=min(n_comp, len(X) - 1), svd_solver="randomized", random_state=0).fit(X)
    coeffs = pca.transform(X)

    fig = plt.figure(figsize=(14, 7))
    ax = fig.add_subplot(2, 9, 1)
    ax.imshow(pca.mean_.reshape(size, size), cmap="gray"); ax.set_title("mean face"); ax.axis("off")
    for k in range(16):
        ax = fig.add_subplot(2, 9, k + 2 + (k >= 8))
        ax.imshow(pca.components_[k].reshape(size, size), cmap="RdBu_r")
        ax.set_title(f"eigenface {k+1}", fontsize=8); ax.axis("off")
    savefig(fig, out, "03a_eigenfaces.png")

    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(15, 4))
    a1.semilogy(pca.singular_values_, "o-", ms=2); a1.set(title="Singular values σk", xlabel="k")
    a2.plot(np.cumsum(pca.explained_variance_ratio_)); a2.set(title="Cumulative energy", xlabel="rank r")
    i = 0
    recon = [X[i]] + [pca.mean_ + coeffs[i, :r] @ pca.components_[:r] for r in (5, 25, 75, n_comp)]
    a3.imshow(np.hstack([r.reshape(size, size) for r in recon]), cmap="gray"); a3.axis("off")
    a3.set_title(f"original | rank 5 | 25 | 75 | {n_comp}")
    savefig(fig, out, "03b_svd_spectrum_reconstruction.png")

    # whiten the leading components so lighting (first few modes) doesn't dominate
    rep = coeffs[:, 3:] / np.sqrt(pca.explained_variance_[3:])
    return rep / np.linalg.norm(rep, axis=1, keepdims=True)


# ----------------------------------------------------------------------------
# 4-5. clustering + evaluation
# ----------------------------------------------------------------------------
def cluster(emb, method, threshold, min_cluster_size):
    if method == "agglomerative":
        from sklearn.cluster import AgglomerativeClustering
        return AgglomerativeClustering(n_clusters=None, distance_threshold=threshold,
                                       metric="cosine", linkage="average").fit_predict(emb)
    from sklearn.cluster import HDBSCAN
    from sklearn.decomposition import PCA
    low = PCA(64, random_state=0).fit_transform(emb)
    lab = HDBSCAN(min_cluster_size=min_cluster_size).fit_predict(low)
    noise = lab == -1                                     # noise -> its own singleton
    lab[noise] = lab.max() + 1 + np.arange(noise.sum())
    return lab


def evaluate(df, out):
    from sklearn import metrics
    y, c = pd.factorize(df.name)[0], df.cluster.values
    C = metrics.cluster.contingency_matrix(y, c, sparse=True)
    comb = lambda v: (v * (v - 1) / 2).sum()
    tp = comb(C.data.astype(np.float64))
    pred_pairs = comb(np.asarray(C.sum(0)).ravel().astype(np.float64))
    true_pairs = comb(np.asarray(C.sum(1)).ravel().astype(np.float64))
    res = dict(
        n_images=len(df), n_people=int(df.name.nunique()), n_clusters=int(df.cluster.nunique()),
        ARI=metrics.adjusted_rand_score(y, c), NMI=metrics.normalized_mutual_info_score(y, c),
        homogeneity=metrics.homogeneity_score(y, c),      # each cluster = one person?
        completeness=metrics.completeness_score(y, c),    # each person = one cluster?
        pairwise_precision=tp / max(pred_pairs, 1), pairwise_recall=tp / max(true_pairs, 1))
    print("Clustering:", json.dumps(res, indent=1))
    json.dump(res, open(os.path.join(out, "clustering_metrics.json"), "w"), indent=1)

    g = df.groupby("cluster")
    clusters = g.agg(size=("name", "size"), n_identities=("name", "nunique"),
                     majority=("name", lambda s: s.value_counts().index[0]),
                     purity=("name", lambda s: s.value_counts().iloc[0] / len(s)),
                     **{a: (a, "mean") for a in ATTRS}).sort_values("size", ascending=False)
    clusters.to_csv(os.path.join(out, "clusters.csv"))
    people = df.groupby("name").agg(n_images=("cluster", "size"), n_clusters=("cluster", "nunique"),
                                    frac_main=("cluster", lambda s: s.value_counts().iloc[0] / len(s)))
    people.sort_values("n_images", ascending=False).to_csv(os.path.join(out, "people.csv"))

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4))
    a1.hist(clusters["size"], bins=np.logspace(0, np.log10(clusters["size"].max() + 1), 40))
    a1.set(xscale="log", yscale="log", title="Cluster size distribution", xlabel="size")
    big = clusters[clusters["size"] >= 3]
    a2.hist(big.purity, bins=30); a2.set(title="Purity of clusters with ≥3 images", xlabel="purity")
    savefig(fig, out, "04_cluster_stats.png")
    return clusters, people


# ----------------------------------------------------------------------------
# 6. visualizations
# ----------------------------------------------------------------------------
def thumb(path):
    return Image.open(path).crop((60, 50, 190, 200))


def montage_rows(rows, out, name, title, per_row=10):
    """rows: list of (row_label, [(path, caption), ...])"""
    if not rows:
        return
    fig, axes = plt.subplots(len(rows), per_row + 1, figsize=(1.5 * (per_row + 1), 1.9 * len(rows)))
    axes = np.atleast_2d(axes)
    for ax in axes.ravel():
        ax.axis("off")
    for r, (label, items) in enumerate(rows):
        axes[r, 0].text(0.95, 0.5, label, ha="right", va="center", fontsize=8, wrap=True)
        for k, (p, cap) in enumerate(items[:per_row]):
            axes[r, k + 1].imshow(thumb(p)); axes[r, k + 1].set_title(cap, fontsize=6)
    fig.suptitle(title)
    savefig(fig, out, name)


def embed_2d(X):
    try:
        import umap
        return umap.UMAP(n_neighbors=15, min_dist=0.1, metric="cosine", random_state=0).fit_transform(X), "UMAP"
    except ImportError:
        from sklearn.manifold import TSNE
        return TSNE(metric="cosine", init="pca", random_state=0).fit_transform(X), "t-SNE"


def visualize(df, emb, eig, clusters, people, out, top=15):
    from matplotlib.offsetbox import OffsetImage, AnnotationBbox
    xy, how = embed_2d(emb)
    xy_e, _ = embed_2d(eig)
    df["x"], df["y"] = xy[:, 0], xy[:, 1]
    top_people = people.sort_values("n_images", ascending=False).index[:top]
    cmap = plt.get_cmap("tab20")

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    for ax, P, ttl in [(axes[0], xy, "FaceNet embedding"), (axes[1], xy_e, "Eigenface (pixel) space")]:
        ax.scatter(P[:, 0], P[:, 1], s=1, c="lightgrey")
        for k, n in enumerate(top_people):
            m = (df.name == n).values
            ax.scatter(P[m, 0], P[m, 1], s=5, color=cmap(k % 20), label=n.replace("_", " "))
        ax.set_title(f"{how} of {ttl}: {top} most-photographed people"); ax.set_xticks([]); ax.set_yticks([])
    axes[0].legend(fontsize=7, markerscale=3, loc="best")
    savefig(fig, out, "05a_map_identities_facenet_vs_eigen.png")

    fig, ax = plt.subplots(figsize=(14, 14))
    ax.scatter(xy[:, 0], xy[:, 1], s=1, c="lightgrey")
    sample = df.sample(min(350, len(df)), random_state=0)
    for _, r in sample.iterrows():
        ax.add_artist(AnnotationBbox(OffsetImage(np.asarray(thumb(r.path).resize((32, 37))), zoom=1),
                                     (r.x, r.y), frameon=False))
    ax.set_title(f"{how} with thumbnails: look for neighbourhoods of pose, lighting, glasses, B/W...")
    ax.set_xticks([]); ax.set_yticks([])
    savefig(fig, out, "05b_map_thumbnails.png")

    fig, ax = plt.subplots(figsize=(9, 8))
    sc = ax.scatter(df.x, df.y, s=2, c=df.abs_yaw.clip(0, 0.6), cmap="viridis")
    plt.colorbar(sc, label="|yaw| (head turn)")
    ax.set_title("Is pose organised in the embedding? (it should NOT be, ideally)")
    savefig(fig, out, "05c_map_colored_by_yaw.png")

    def items(sub, cap):
        return [(r.path, cap(r)) for _, r in sub.iterrows()]
    big = clusters.head(12)
    montage_rows([(f"cluster {cid}\n{c.majority.replace('_',' ')}\nn={c['size']} purity={c.purity:.2f}",
                   items(df[df.cluster == cid].head(10), lambda r: r["name"].split("_")[-1]))
                  for cid, c in big.iterrows()], out, "06a_largest_clusters.png", "Largest clusters")

    impure = clusters[clusters["size"] >= 4].sort_values("purity").head(12)
    montage_rows([(f"cluster {cid}\n{c.n_identities} people\npurity={c.purity:.2f}",
                   items(df[df.cluster == cid].head(10), lambda r: r["name"].replace("_", " ")[:16]))
                  for cid, c in impure.iterrows()], out, "06b_most_impure_clusters.png",
                 "Clusters that MERGED different people: what do they share?")

    split = people[people.n_images >= 5].sort_values("frac_main").head(12)
    montage_rows([(f"{n.replace('_',' ')}\n{p.n_clusters} clusters",
                   items(df[df.name == n].sort_values("cluster").head(10), lambda r: f"c{r.cluster}"))
                  for n, p in split.iterrows()], out, "06c_most_split_people.png",
                 "People SPLIT across clusters: what differs between the groups?")


# ----------------------------------------------------------------------------
# 7. difficulty + attribute analysis
# ----------------------------------------------------------------------------
def difficulty(df, emb, chunk=1024):
    y = pd.factorize(df.name)[0]
    n = len(emb)
    imp, nn_ok = np.empty(n, np.float32), np.zeros(n, bool)
    for s in tqdm(range(0, n, chunk), desc="Difficulty"):
        rows = np.arange(s, min(s + chunk, n))
        S = emb[rows] @ emb.T
        S[np.arange(len(rows)), rows] = -np.inf
        nn_ok[rows] = y[S.argmax(1)] == y[rows]
        S[y[rows][:, None] == y[None, :]] = -np.inf
        imp[rows] = S.max(1)
    sums = np.zeros((y.max() + 1, emb.shape[1]), np.float32)
    np.add.at(sums, y, emb)
    loo = sums[y] - emb                                     # centroid of the person's OTHER photos
    has = np.bincount(y)[y] > 1
    gen = np.full(n, np.nan, np.float32)
    gen[has] = np.sum(emb[has] * loo[has], 1) / np.linalg.norm(loo[has], axis=1)
    df["genuine_sim"], df["impostor_sim"] = gen, imp
    df["margin"] = gen - imp                                 # <0 => closer to a stranger than to self
    df["nn_correct"] = np.where(has, nn_ok, np.nan)
    return loo


def attribute_analysis(df, out):
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.inspection import permutation_importance
    from sklearn.model_selection import train_test_split
    d = df[df.margin.notna() & df.detected.astype(bool)].dropna(subset=ATTRS)
    print(f"Attribute analysis on {len(d)} images; {(d.margin < 0).mean():.1%} have negative margin")

    rho = d[ATTRS].corrwith(d.margin, method="spearman").sort_values()
    fig, ax = plt.subplots(figsize=(7, 4))
    rho.plot.barh(ax=ax, color=["tab:red" if v < 0 else "tab:green" for v in rho])
    ax.set(title="Spearman correlation of attribute with recognition margin", xlabel="ρ")
    savefig(fig, out, "07a_attribute_correlations.png")

    cols = 5
    fig, axes = plt.subplots(math.ceil(len(ATTRS) / cols), cols, figsize=(18, 7))
    for ax, a in zip(axes.ravel(), ATTRS):
        bins = pd.qcut(d[a].rank(method="first"), 10, labels=False)
        g = d.groupby(bins).agg(x=(a, "median"), m=("margin", "mean"), acc=("nn_correct", "mean"))
        ax.plot(g.x, g.m, "o-", label="mean margin"); ax.set_title(a); ax.set_xlabel("decile median")
        ax2 = ax.twinx(); ax2.plot(g.x, g.acc, "s--", color="tab:orange", label="rank-1 acc")
        ax2.set_ylim(min(0.8, g.acc.min() - .02), 1.0)
    axes.ravel()[0].legend(loc="lower left", fontsize=7)
    fig.suptitle("Recognition margin (blue) and nearest-neighbour accuracy (orange) across attribute deciles")
    fig.tight_layout()
    savefig(fig, out, "07b_attribute_deciles.png")

    Xtr, Xte, ytr, yte = train_test_split(d[ATTRS], d.margin, test_size=0.25, random_state=0)
    rf = RandomForestRegressor(n_estimators=300, min_samples_leaf=10, n_jobs=-1, random_state=0).fit(Xtr, ytr)
    pi = permutation_importance(rf, Xte, yte, n_repeats=10, random_state=0, n_jobs=-1)
    imp = pd.Series(pi.importances_mean, ATTRS).sort_values()
    fig, ax = plt.subplots(figsize=(7, 4))
    imp.plot.barh(ax=ax, xerr=pd.Series(pi.importances_std, ATTRS)[imp.index])
    ax.set(title=f"Permutation importance for predicting margin (test R²={rf.score(Xte, yte):.2f})")
    savefig(fig, out, "07c_attribute_importance.png")

    hard, easy = d.nsmallest(20, "margin"), d.nlargest(20, "margin")
    cap = lambda r: f"{r['name'].split('_')[-1]} m={r.margin:.2f}"
    montage_rows([("hardest", [(r.path, cap(r)) for _, r in hard.head(10).iterrows()]),
                  ("", [(r.path, cap(r)) for _, r in hard.iloc[10:].iterrows()]),
                  ("easiest", [(r.path, cap(r)) for _, r in easy.head(10).iterrows()]),
                  ("", [(r.path, cap(r)) for _, r in easy.iloc[10:].iterrows()])],
                 out, "07d_hardest_vs_easiest.png", "Lowest vs highest recognition margin")
    d.to_csv(os.path.join(out, "per_image_difficulty.csv"), index=False)


# ----------------------------------------------------------------------------
# 8. occlusion sensitivity
# ----------------------------------------------------------------------------
def occlusion(df, boxes, loo, out, device, n=30, patch=24, stride=8):
    import torch
    _, model = load_models(device)
    cand = df.index[df.margin.notna() & df.detected.astype(bool)].values
    sel = np.random.default_rng(0).choice(cand, size=min(n, len(cand)), replace=False)
    pos = list(range(0, 160 - patch + 1, stride))
    heats, shown = [], []
    for i in tqdm(sel, desc="Occlusion"):
        face = aligned_tensor(Image.open(df.path[i]).convert("RGB"), boxes[i])
        ref = torch.tensor(loo[i] / np.linalg.norm(loo[i]))
        batch = [face]
        for r in pos:
            for c in pos:
                f = face.clone(); f[:, r:r + patch, c:c + patch] = 0.0   # 0 == mid grey after standardisation
                batch.append(f)
        with torch.no_grad():
            e = torch.cat([model(torch.stack(batch[k:k + 128]).to(device)).cpu()
                           for k in range(0, len(batch), 128)])
        s = (e @ ref).numpy()
        heat = np.zeros((160, 160)); cnt = np.zeros((160, 160))
        for k, (r, c) in enumerate([(r, c) for r in pos for c in pos]):
            heat[r:r + patch, c:c + patch] += s[0] - s[k + 1]               # similarity drop
            cnt[r:r + patch, c:c + patch] += 1
        heat /= np.maximum(cnt, 1)
        heats.append(heat)
        if len(shown) < 6:
            shown.append(((face.permute(1, 2, 0).numpy() * 128 + 127.5) / 255, heat, df.name[i]))

    fig, axes = plt.subplots(2, len(shown) + 1, figsize=(2.6 * (len(shown) + 1), 5.5))
    for k, (img, h, nm) in enumerate(shown):
        axes[0, k].imshow(img.clip(0, 1)); axes[0, k].set_title(nm.replace("_", " "), fontsize=7)
        axes[1, k].imshow(img.clip(0, 1)); axes[1, k].imshow(h, cmap="jet", alpha=.5)
    mean_heat = np.mean(heats, 0)
    axes[0, -1].imshow(np.mean([s[0] for s in shown], 0).clip(0, 1)); axes[0, -1].set_title("mean face")
    axes[1, -1].imshow(mean_heat, cmap="jet"); axes[1, -1].set_title(f"avg over {len(heats)} faces")
    for ax in axes.ravel():
        ax.axis("off")
    fig.suptitle("Occlusion sensitivity: red = covering this region hurts identity similarity most")
    savefig(fig, out, "08_occlusion_sensitivity.png")


# ----------------------------------------------------------------------------
# ---- EDIT THESE to change what the VS Code "Run" button does ----------------
LFW_DIR = r"D:\Manifest\faces\lfw\lfw-deepfunneled"   # folder with the person folders
PAIRS_FILE = r"D:\Manifest\faces\lfw\pairs.csv"       # pairs.csv or pairs.txt
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")  # next to this script
MAX_PEOPLE = 300      # quick test; set to None to run on all 5749 people
# ------------------------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lfw", default=LFW_DIR, help="folder containing <Name>/<Name>_0001.jpg")
    ap.add_argument("--pairs", default=PAIRS_FILE, help="pairs.csv / pairs.txt")
    ap.add_argument("--out", default=OUT_DIR)
    ap.add_argument("--method", choices=["agglomerative", "hdbscan"], default="agglomerative")
    ap.add_argument("--threshold", type=float, help="cosine-distance cut (default: learned from pairs)")
    ap.add_argument("--min-cluster-size", type=int, default=3, help="HDBSCAN only")
    ap.add_argument("--min-images", type=int, default=1, help="drop people with fewer images")
    ap.add_argument("--max-people", type=int, default=MAX_PEOPLE, help="random subset of people for quick runs")
    ap.add_argument("--occlusion-n", type=int, default=30)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    if not os.path.isdir(args.lfw):
        raise SystemExit(f"Can't find the image folder:\n  {args.lfw}\n"
                         "Is the USB drive plugged in, and is it still drive D:? "
                         "Edit LFW_DIR near the bottom of the script if not.")
    sub = os.path.join(args.lfw, os.path.basename(args.lfw))   # Kaggle sometimes nests it twice
    if os.path.isdir(sub) and not glob.glob(os.path.join(args.lfw, "*", "*.jpg")):
        args.lfw = sub
    if args.pairs and not os.path.isfile(args.pairs):
        print(f"WARNING: pairs file not found ({args.pairs}); skipping verification, using threshold 0.6")
        args.pairs = None
    os.makedirs(args.out, exist_ok=True)
    print(f"Images: {args.lfw}\nResults: {args.out}")

    import torch
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    df = list_images(args.lfw, args.min_images, args.max_people)
    print(f"{len(df)} images of {df.name.nunique()} people, device={device}")

    df, emb, boxes = compute_embeddings(df, args.out, device)
    eig = eigenfaces(df, args.out)

    thr = args.threshold
    if args.pairs:
        pairs = load_pairs(args.pairs, df)
        print(f"{len(pairs)} usable pairs")
        if len(pairs):
            learned = verification(pairs, {"FaceNet": emb, "Eigenfaces": eig}, args.out)
            thr = thr if thr is not None else learned
    thr = 0.6 if thr is None else thr
    print(f"Clustering with method={args.method}, cosine-distance threshold={thr:.3f}")

    df["cluster"] = cluster(emb, args.method, thr, args.min_cluster_size)
    clusters, people = evaluate(df, args.out)
    loo = difficulty(df, emb)
    visualize(df, emb, eig, clusters, people, args.out)
    attribute_analysis(df, args.out)
    if args.occlusion_n > 0:
        occlusion(df, boxes, loo, args.out, device, n=args.occlusion_n)
    df.to_csv(os.path.join(args.out, "images_with_clusters.csv"), index=False)
    print("Done. Results in", args.out)


if __name__ == "__main__":
    main()