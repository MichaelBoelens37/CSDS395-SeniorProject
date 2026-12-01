#!/usr/bin/env python3
"""
photo_pipeline.py - CSDS 395 senior project. Backend for the mobile app.

One photo in  ->  JSON + images out.

Given a photo (e.g. one taken on a phone) it runs the whole analysis in one call:

  1. DETECTION   YOLO's person-detection confidence (detected or not).
  2. FEATURES    Which parts of the person YOLO relies on most (head / torso /
                 arms / legs / background), by covering each and measuring the drop.
  3. SIMILARITY  Where this photo sits among the analysed photos (results.csv):
                 brighter than X%, people with similar values were detected Y% of the time.
  4. PATTERNS    Prints every generated pattern onto the person's clothing, re-runs
                 YOLO, and reports how much each lowers the detection confidence.
                 Ranks them and picks the best.

Everything is written to --out-dir:
  results.json          all numbers, plus the paths of the images below (the app reads this)
  report.png            detection + feature-importance + heatmap
  best_patterned.png    the photo with the single most-effective pattern on it
  patterns_grid.png     original + every patterned version, each labelled with its confidence
  patterned/NN_*.png    each patterned photo on its own (so the app can show any of them)
The JSON is also printed to stdout.

Needs check_my_photo.py and patternMake.py in the same folder.

Run
  python photo_pipeline.py --image my_photo.jpg
  python photo_pipeline.py --image my_photo.jpg --patterns-dir generated_patterns
  python photo_pipeline.py --image my_photo.jpg --num-patterns 12 --region clothes

This studies YOLO's robustness on the user's own photo and model. Not for evading real systems.
"""
import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import pandas as pd

import check_my_photo as cmp     # reused: detection, regions, measurements, similarity, report
import patternMake as makePattern  # reused: pattern generator (your file is patternMake.py)

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".webp")
PATTERN_TILE = 256               # size a generated pattern is made at before being tiled onto the photo

# properties measured on BOTH the user's photo (check_my_photo) and the analysed dataset (results.csv),
# with a plain-English note on what the analysis found about each.
FACTOR_LABELS = {
    "person_area_frac": ("how much of the frame you fill", "bigger in frame = easier to detect"),
    "person_height_px": ("your size in the photo", "taller in frame = easier to detect"),
    "person_bg_contrast": ("how much you stand out from the background", "more contrast = easier to detect"),
    "contrast": ("overall image contrast", "higher contrast = easier to detect"),
    "brightness": ("overall brightness", "mid brightness = easier; very dark/bright = harder"),
    "sharpness_log": ("how sharp vs blurry the photo is", "sharper = easier to detect"),
}


# ============================================================================================
# applying a pattern to the person
# ============================================================================================
def clothing_mask(masks, region):
    """Union of the body regions we print on. 'clothes' = torso+arms+legs; 'person' adds head."""
    keys = ["torso / clothing", "arms", "legs"] + (["head"] if region == "person" else [])
    out = None
    for k in keys:
        if k in masks:
            out = masks[k] if out is None else (out | masks[k])
    return out if out is not None else np.zeros(masks["background"].shape, bool)


def tile_to(tile, H, W):
    ry, rx = math.ceil(H / tile.shape[0]), math.ceil(W / tile.shape[1])
    return np.tile(tile, (ry, rx, 1))[:H, :W]


def apply_pattern(img, mask, tile_bgr, keep_shading=True):
    """Print a pattern tile onto the masked region, keeping the garment's shading."""
    H, W = img.shape[:2]
    pat = tile_to(tile_bgr, H, W).astype(np.float32)
    if keep_shading:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
        m = gray[mask].mean() if mask.any() else 1.0
        shade = np.clip(gray / (m + 1e-6), 0.4, 1.4)[..., None]
        pat = np.clip(pat * shade, 0, 255)
    out = img.copy()
    out[mask] = pat[mask].astype(np.uint8)
    return out


# ============================================================================================
# the pattern set
# ============================================================================================
def pattern_from_png(path):
    bgr = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        return None
    return bgr


def generate_pattern(seed, style="random"):
    """Make a seamless pattern tile with makePattern and return it as a BGR array."""
    px, used = makePattern.create_pattern(PATTERN_TILE, PATTERN_TILE, seed, repeats=3, style=style)
    rgb = np.frombuffer(bytes(px), np.uint8).reshape(PATTERN_TILE, PATTERN_TILE, 3)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), used


def load_patterns(patterns_dir, num_patterns, seed):
    """Either load every PNG in patterns_dir, or generate num_patterns fresh ones."""
    patterns = []
    if patterns_dir:
        for p in sorted(Path(patterns_dir).iterdir()):
            if p.suffix.lower() in IMAGE_EXTENSIONS:
                tile = pattern_from_png(p)
                if tile is not None:
                    patterns.append((p.stem, tile))
    if not patterns:                                   # none given (or folder empty): generate them
        rng = np.random.default_rng(seed)
        for i in range(num_patterns):
            tile, style = generate_pattern(int(rng.integers(2**32)))
            patterns.append((f"gen_{i + 1:02d}_{style}", tile))
    return patterns


# ============================================================================================
# detectability: what is making THIS person detectable, ranked by what the dataset proved matters
# ============================================================================================
def detectability_factors(measured, results_csv):
    """Rank the measured properties by how much they drive detection in the analysed data
    (Spearman correlation with YOLO confidence), and say which way each pushes THIS photo.
    Returns (factors list, note). Needs results.csv from person_detection_analysis.py."""
    p = Path(results_csv)
    if not p.exists():
        return [], f"No results.csv at {results_csv}; run person_detection_analysis.py to enable this."
    df = pd.read_csv(p)
    if "has_person" in df:                       # people photos only
        df = df[df.has_person == 1]
    if "person_conf" not in df or len(df) < 20:
        return [], "results.csv has too little data to rank factors."

    factors = []
    for key, (label, direction) in FACTOR_LABELS.items():
        if key not in df or key not in measured or pd.isna(measured[key]):
            continue
        vals = df[key].dropna()
        if vals.nunique() < 5:
            continue
        importance = vals.corr(df.loc[vals.index, "person_conf"], method="spearman")
        if pd.isna(importance):
            continue
        pct = float((vals < measured[key]).mean())          # where this photo sits in the dataset
        # does this photo sit on the "more detectable" side of this factor?
        toward_detectable = (importance > 0 and pct > 0.55) or (importance < 0 and pct < 0.45)
        toward_hidden = (importance > 0 and pct < 0.45) or (importance < 0 and pct > 0.55)
        effect = ("makes you MORE detectable" if toward_detectable
                  else "helps hide you" if toward_hidden else "roughly neutral")
        factors.append({
            "factor": label,
            "importance": round(abs(float(importance)), 3),   # how much this trait matters, 0..1
            "your_percentile": round(pct, 2),
            "effect_on_you": effect,
            "what_the_data_shows": direction,
        })
    factors.sort(key=lambda f: f["importance"], reverse=True)
    return factors, None


def detectability_verdict(factors, best_pattern, base):
    """#2: honest ceiling. Weigh the best pattern against the dominant underlying factor."""
    if not factors:
        return None
    dominant = factors[0]["factor"]
    if best_pattern is None:
        return {"dominant_factor": dominant,
                "message": f"The biggest driver of your detectability is {dominant}."}
    after = best_pattern["confidence_after"]
    still = best_pattern["still_detected"]
    if still:
        msg = (f"The best pattern lowers YOLO's confidence from {base:.2f} to {after:.2f}, but you're "
               f"still detected. The biggest driver of your detectability is {dominant}, which a "
               f"clothing pattern doesn't change, so a pattern alone won't hide you here.")
    else:
        msg = (f"The best pattern drops YOLO's confidence from {base:.2f} to {after:.2f}, below the "
               f"{cmp.DETECT_THRESHOLD} cutoff. Note your largest underlying factor is {dominant}; "
               f"if the photo changes (e.g. you appear larger or better lit) the pattern may not be enough.")
    return {"dominant_factor": dominant,
            "best_pattern_confidence_after": after,
            "still_detected_with_best_pattern": still,
            "message": msg}


# ============================================================================================
# figures
# ============================================================================================
def grid_figure(original_rgb, base, items, out_path, cols=4):
    """items: list of (name, rgb_image, conf). First cell is the original."""
    cells = [("original", original_rgb, base)] + items
    rows = math.ceil(len(cells) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.4 * rows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (name, img, conf) in zip(axes.ravel(), cells):
        ax.imshow(img)
        flag = "  MISSED" if conf < cmp.DETECT_THRESHOLD else ""
        ax.set_title(f"{name}\nconf {conf:.2f}{flag}", fontsize=8)
    fig.suptitle("Original vs each pattern (YOLO person confidence)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


# ============================================================================================
# main
# ============================================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", required=True, help="the input photo")
    ap.add_argument("--out-dir", default="pipeline_out", help="where JSON + images are written")
    ap.add_argument("--patterns-dir", default=None,
                    help="folder of pattern PNGs (e.g. makePattern output). If omitted, patterns are generated.")
    ap.add_argument("--num-patterns", type=int, default=8, help="how many to generate when --patterns-dir is not given")
    ap.add_argument("--learned-pattern", default="best_pattern.png",
                    help="your optimized adversarial pattern PNG; tested on every run if this file exists "
                         "(default: best_pattern.png next to the script)")
    ap.add_argument("--region", choices=["clothes", "person"], default="clothes",
                    help="print patterns on the clothing only, or the whole body")
    ap.add_argument("--results", default=cmp.DEFAULT_RESULTS, help="results.csv for the similarity comparison")
    ap.add_argument("--keep-top", type=int, default=3, help="how many patterned photos to save individually")
    ap.add_argument("--device", default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out = Path(args.out_dir)
    (out / "patterned").mkdir(parents=True, exist_ok=True)

    img = cmp.load_photo(args.image)
    models = cmp.Models(args.device)
    base, box = models.detect([img])[0]

    result = {
        "input": str(args.image),
        "detection": {"confidence": round(base, 4),
                      "detected": bool(base >= cmp.DETECT_THRESHOLD),
                      "threshold": cmp.DETECT_THRESHOLD},
        "images": {},
    }

    if box is None:
        result["note"] = "No person detected in the photo; skipped feature and pattern analysis."
        _write(result, out)
        return

    # ---- 2. features: which regions YOLO relies on ----
    kp = models.pose(img, box)
    masks = cmp.region_masks(img.shape[:2], box, kp)
    after = cmp.region_drops(img, masks, models)       # {region: confidence when covered}
    heat = cmp.occlusion_map(img, models, base)
    regions = {name: {"confidence_when_covered": round(after[name], 4),
                      "drop": round(base - after[name], 4)} for name in after}
    most_important = min(after, key=lambda n: after[n]) if after else None
    result["features"] = {"most_important_region": most_important, "regions": regions}

    # ---- 3. measurements + similarity ----
    m = cmp.measurements(img, box, masks)
    result["measurements"] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()}
    result["similarity"] = [
        {"attribute": label, "higher_than_fraction": round(pct, 3),
         "similar_photos_detection_rate": round(rate, 3), "n": int(n)}
        for label, pct, rate, n in cmp.compare_with_results(m, args.results)
    ]

    # ---- 4. patterns: print each onto the clothing, measure the drop ----
    cloth = clothing_mask(masks, args.region)
    patterns = load_patterns(args.patterns_dir, args.num_patterns, args.seed)
    # always include the optimized "learned" pattern if the file is present
    if args.learned_pattern and Path(args.learned_pattern).exists():
        learned_tile = pattern_from_png(args.learned_pattern)
        if learned_tile is not None:
            patterns.insert(0, ("learned_optimized", learned_tile))
            print(f"  including learned pattern: {args.learned_pattern}")
    patterned = [apply_pattern(img, cloth, tile) for _, tile in patterns]
    confs = models.conf(patterned)

    rows = []
    for (name, _), pimg, c in zip(patterns, patterned, confs):
        rows.append({"pattern": name, "confidence_after": round(float(c), 4),
                     "drop": round(float(base - c), 4),
                     "still_detected": bool(c >= cmp.DETECT_THRESHOLD)})
    order = sorted(range(len(rows)), key=lambda i: confs[i])     # lowest confidence first = best
    result["patterns"] = [rows[i] for i in order]
    result["best_pattern"] = rows[order[0]] if order else None

    # ---- 5. detectability: what's making you detectable + an honest verdict ----
    factors, note = detectability_factors(m, args.results)
    result["detectability"] = {
        "factors": factors,                                      # ranked by what the data proved matters
        "verdict": detectability_verdict(factors, result["best_pattern"], base),
    }
    if note:
        result["detectability"]["note"] = note

    # ---- images for the app ----
    report_path = out / "report.png"
    cmp.save_report(img, box, masks, base, after, heat, report_path)
    result["images"]["report"] = str(report_path)

    rgb_versions = [cv2.cvtColor(p, cv2.COLOR_BGR2RGB) for p in patterned]
    best_i = order[0]
    best_path = out / "best_patterned.png"
    cv2.imwrite(str(best_path), patterned[best_i])
    result["images"]["best_patterned"] = str(best_path)

    saved = []
    for rank, i in enumerate(order[:args.keep_top], start=1):
        p = out / "patterned" / f"{rank:02d}_{patterns[i][0]}.png"
        cv2.imwrite(str(p), patterned[i])
        saved.append({"pattern": patterns[i][0], "confidence_after": round(float(confs[i]), 4), "image": str(p)})
    result["images"]["top_patterned"] = saved

    grid_path = out / "patterns_grid.png"
    grid_figure(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), base,
                [(patterns[i][0], rgb_versions[i], float(confs[i])) for i in order], grid_path)
    result["images"]["patterns_grid"] = str(grid_path)

    _write(result, out)


def _write(result, out):
    (out / "results.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()