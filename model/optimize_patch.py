#!/usr/bin/env python3
"""
optimize_patch.py - CSDS 395 senior project.

Learn an adversarial clothing patch by OPTIMISATION instead of picking a pre-made
pattern. Starting from a photo of a person, it adjusts the pattern's pixels with
gradient descent so that, when printed on the clothing, YOLO's person-detection
confidence drops as far as possible.

  loss = L_det (YOLO's person confidence)  +  lambda_tv * L_tv (smoothness)

It also uses EoT-lite (Expectation over Transformation): each step the patch is
randomly rotated, scaled, brightened and lightly warped before YOLO sees it, so the
learned pattern survives real-world variation rather than overfitting one exact view.
(Full Thin-Plate-Spline cloth modelling is the next step beyond this - see the writeup.)

Outputs (in --out-dir):
  learned_pattern.png   the optimised pattern tile (feed it to photo_pipeline via --patterns-dir)
  before_after.png      the photo plain vs wearing the learned pattern, with YOLO's confidence
  training_curve.png    person confidence over the optimisation
  results.json          final numbers

Needs check_my_photo.py in the same folder (for loading the photo + finding the clothing).

Run
  python optimize_patch.py --image my_photo.jpg --grad-check   # FIRST: does YOLO backprop work?
  python optimize_patch.py --image my_photo.jpg                # optimise
  python optimize_patch.py --image my_photo.jpg --iters 80 --eot-batch 2   # faster on CPU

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

import CheckMyPhoto as cmp     # reused: load_photo, Models, region_masks

IMGSZ = 640
DETECT_THRESHOLD = 0.25


# ============================================================================================
# differentiable YOLO (gradients flow from the person score to the patch)
# ============================================================================================
class DiffYOLO:
    """Calls the raw ultralytics model (model.model) instead of .predict(), which does NMS and
    detaches. Returns the per-anchor person probability, which IS differentiable w.r.t. the image."""
    def __init__(self, weights="yolov8n.pt", device="cpu"):
        from ultralytics import YOLO
        self.net = YOLO(weights).model.to(device).eval()
        for p in self.net.parameters():
            p.requires_grad_(False)
        self.device = device

    def person_scores(self, imgs):
        out = self.net(imgs)
        preds = out[0] if isinstance(out, (list, tuple)) else out    # v8 eval: [B, 4+nc, N]
        if preds.dim() != 3:
            raise RuntimeError(f"Unexpected YOLO output {tuple(preds.shape)}; this targets ultralytics v8/11.")
        return preds[:, 4, :]                                        # channel 4 = class 0 = person


def detection_loss(scores, mode="topk", k=10, tau=DETECT_THRESHOLD):
    """mode 'topk': mean of the k highest person anchors (smooth).
       mode 'hinge': push EVERY anchor's person score below the cutoff tau (more aggressive)."""
    import torch
    if mode == "hinge":
        return torch.clamp(scores - tau, min=0.0).mean()
    topk = torch.topk(scores, min(k, scores.shape[1]), dim=1).values
    return topk.mean()


def tv_loss(patch):
    dh = (patch[:, :, 1:, :] - patch[:, :, :-1, :]).abs().mean()
    dw = (patch[:, :, :, 1:] - patch[:, :, :, :-1]).abs().mean()
    return dh + dw


def printable_colors(device):
    """A small stand-in printer gamut (27 colours). Swap in a real printability file if you have one."""
    import itertools
    import torch
    vals = [0.0, 0.5, 1.0]
    return torch.tensor(list(itertools.product(vals, vals, vals)), dtype=torch.float32, device=device)


def nps_loss(patch, print_colors):
    """Non-Printability Score: each pixel's distance to the nearest printable colour.
    Minimising it pushes the pattern toward colours a printer can actually reproduce."""
    import torch
    p = patch[0].reshape(3, -1).t()               # [P*P, 3]
    return torch.cdist(p, print_colors).min(dim=1).values.mean()


# ============================================================================================
# photo -> tensors
# ============================================================================================
def clothing_mask(masks, region):
    keys = ["torso / clothing", "arms", "legs"] + (["head"] if region == "person" else [])
    out = None
    for k in keys:
        if k in masks:
            out = masks[k] if out is None else (out | masks[k])
    return out if out is not None else np.zeros(masks["background"].shape, bool)


def _shade_full(bgr, mask_bool):
    """Per-pixel brightness of the clothing region, so the pattern keeps the garment's folds."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
    mu = gray[mask_bool].mean() if mask_bool.any() else 1.0
    return np.clip(gray / (mu + 1e-6), 0.4, 1.4)


def load_scene(image, region, device):
    """Load the photo, find the clothing, and return everything the optimiser and the
    final full-resolution render need, as a dict."""
    import torch
    bgr = cmp.load_photo(image)                       # full-resolution BGR (already upright-corrected)
    models = cmp.Models(device if device != "cpu" else None)
    base, box = models.detect([bgr])[0]
    if box is None:
        raise SystemExit("No person detected in the photo; nothing to optimise against.")
    kp = models.pose(bgr, box)
    masks = cmp.region_masks(bgr.shape[:2], box, kp)
    mask_full = clothing_mask(masks, region)          # bool, at the photo's own resolution

    rgb = cv2.cvtColor(cv2.resize(bgr, (IMGSZ, IMGSZ)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255
    m = cv2.resize(mask_full.astype(np.float32), (IMGSZ, IMGSZ), interpolation=cv2.INTER_NEAREST)
    gray = rgb.mean(2)
    mu = gray[m > 0.5].mean() if m.sum() else 1.0
    shade = np.clip(gray / (mu + 1e-6), 0.4, 1.4)

    t = lambda a: torch.tensor(a, device=device)      # noqa: E731
    return {
        "img": t(rgb).permute(2, 0, 1)[None], "mask": t(m)[None, None], "shade": t(shade)[None, None],
        "base": base, "models": models,
        "orig_bgr": bgr, "mask_full": mask_full, "shade_full": _shade_full(bgr, mask_full),
    }


def tile_to_np(tile, H, W):
    ry, rx = math.ceil(H / tile.shape[0]), math.ceil(W / tile.shape[1])
    return np.tile(tile, (ry, rx, 1))[:H, :W]


def render_full(patch, orig_bgr, mask_full, shade_full):
    """Print the learned pattern onto the ORIGINAL full-resolution photo (numpy, no gradients)."""
    tile_rgb = (patch[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
    tile_bgr = cv2.cvtColor(tile_rgb, cv2.COLOR_RGB2BGR)
    H, W = orig_bgr.shape[:2]
    pat = tile_to_np(tile_bgr, H, W).astype(np.float32) * shade_full[..., None]
    out = orig_bgr.copy().astype(np.float32)
    out[mask_full] = np.clip(pat[mask_full], 0, 255)
    return out.astype(np.uint8)


# ============================================================================================
# EoT-lite: random rotate / scale / translate / warp / brightness, all differentiable
# ============================================================================================
def eot_grid(device, rng, strength=1.0):
    """A sampling grid for grid_sample: random rotation+scale+translation plus a mild sine warp."""
    import torch
    import torch.nn.functional as F
    ang = math.radians(rng.uniform(-15, 15) * strength)
    sc = rng.uniform(0.8, 1.2)
    tx, ty = rng.uniform(-0.1, 0.1) * strength, rng.uniform(-0.1, 0.1) * strength
    theta = torch.tensor([[[math.cos(ang) / sc, -math.sin(ang) / sc, tx],
                           [math.sin(ang) / sc, math.cos(ang) / sc, ty]]], device=device, dtype=torch.float32)
    grid = F.affine_grid(theta, [1, 3, IMGSZ, IMGSZ], align_corners=False)
    # mild wrinkle: low-frequency sine displacement
    yy, xx = torch.meshgrid(torch.linspace(0, 1, IMGSZ, device=device),
                            torch.linspace(0, 1, IMGSZ, device=device), indexing="ij")
    fx, fy = rng.integers(2, 5), rng.integers(2, 5)
    amp = 0.03 * strength
    disp = torch.stack([torch.sin(2 * math.pi * fx * yy), torch.sin(2 * math.pi * fy * xx)], -1)[None] * amp
    return grid + disp


def tile_patch(patch, device):
    """Tile the P x P patch to cover the whole IMGSZ image."""
    ry = math.ceil(IMGSZ / patch.shape[2])
    rx = math.ceil(IMGSZ / patch.shape[3])
    return patch.repeat(1, 1, ry, rx)[:, :, :IMGSZ, :IMGSZ]


def render(patch, img, mask, shade, device, rng, augment=True):
    """Composite the (optionally EoT-transformed) patch onto the clothing region."""
    import torch.nn.functional as F
    tiled = tile_patch(patch, device)
    if augment:
        tiled = F.grid_sample(tiled, eot_grid(device, rng), align_corners=False, padding_mode="reflection")
        bright = float(rng.uniform(0.7, 1.3))
        tiled = (tiled * bright).clamp(0, 1)
    tiled = (tiled * shade).clamp(0, 1)
    return img * (1 - mask) + tiled * mask


# ============================================================================================
# optimise
# ============================================================================================
def grad_check(yolo, device):
    import torch
    x = torch.rand(1, 3, IMGSZ, IMGSZ, device=device, requires_grad=True)
    detection_loss(yolo.person_scores(x)).backward()
    g = float(x.grad.norm())
    print(f"[grad-check] gradient norm to image = {g:.3e}")
    print("[grad-check] OK, gradients flow." if g > 1e-8 else
          "[grad-check] FAIL: gradient ~0, the differentiable path is broken; the optimiser can't learn.")
    return g


def run_optimization(scene, yolos, args, device, label=""):
    """The core loop. Optimises one patch for the given config; returns (patch, hist)."""
    import torch
    img, mask, shade, base = scene["img"], scene["mask"], scene["shade"], scene["base"]
    print_cols = printable_colors(device) if args.nps else None
    raw = torch.rand(1, 3, args.patch, args.patch, device=device) * 0.2 + 0.4
    raw.requires_grad_(True)
    opt = torch.optim.Adam([raw], lr=args.lr)
    rng = np.random.default_rng(args.seed)

    hist = []
    terms = f"loss={args.loss}" + (" +nps" if args.nps else "") + (" +ensemble" if len(yolos) > 1 else "")
    print(f"[optimise {label}] iters={args.iters} eot-batch={args.eot_batch} {terms} (start conf {base:.3f})")
    for it in range(1, args.iters + 1):
        patch = torch.sigmoid(raw)
        loss_det = 0.0
        for _ in range(args.eot_batch):
            rendered = render(patch, img, mask, shade, device, rng, augment=True)
            for y in yolos:
                loss_det = loss_det + detection_loss(y.person_scores(rendered), args.loss)
        loss_det = loss_det / (args.eot_batch * len(yolos))
        loss = loss_det + args.lambda_tv * tv_loss(patch)
        if args.nps:
            loss = loss + args.lambda_nps * nps_loss(patch, print_cols)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if it % args.log_every == 0 or it == 1:
            with torch.no_grad():
                clean = render(patch, img, mask, shade, device, rng, augment=False)
                conf = float(yolos[0].person_scores(clean).max())
            hist.append({"iter": it, "conf": conf, "loss_det": float(loss_det.detach())})
            print(f"  it {it:4d} | person conf {conf:.3f}")
    return torch.sigmoid(raw).detach(), hist


def _final_conf(patch, scene, yolo, device):
    import torch
    with torch.no_grad():
        worn = render(patch, scene["img"], scene["mask"], scene["shade"], device,
                      np.random.default_rng(0), augment=False)
        return float(yolo.person_scores(worn).max())


def optimise(args, device):
    scene = load_scene(args.image, args.region, device)
    yolos = [DiffYOLO(args.weights, device)]
    if args.ensemble:
        print(f"[ensemble] also optimising against {args.ensemble}")
        yolos.append(DiffYOLO(args.ensemble, device))
    if grad_check(yolos[0], device) < 1e-8:
        raise SystemExit("Stopping: YOLO gradients don't flow on this setup.")
    patch, hist = run_optimization(scene, yolos, args, device)
    return patch, scene, hist, yolos[0]


def ablation(args, device):
    """Run every method on the SAME image + detector and compare their confidence drops."""
    import copy
    scene = load_scene(args.image, args.region, device)
    base_yolo = DiffYOLO(args.weights, device)
    if grad_check(base_yolo, device) < 1e-8:
        raise SystemExit("Stopping: YOLO gradients don't flow on this setup.")
    base = scene["base"]

    configs = [("baseline", {"loss": "topk", "nps": False, "ensemble": None}),
               ("hinge", {"loss": "hinge", "nps": False, "ensemble": None}),
               ("nps", {"loss": "topk", "nps": True, "ensemble": None})]
    if args.ensemble:
        configs.append(("ensemble", {"loss": "topk", "nps": False, "ensemble": args.ensemble}))
    second = DiffYOLO(args.ensemble, device) if args.ensemble else None

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    orig_rgb = cv2.cvtColor(scene["orig_bgr"], cv2.COLOR_BGR2RGB)
    rows = []
    for name, over in configs:
        a = copy.copy(args)
        for k, v in over.items():
            setattr(a, k, v)
        yolos = [base_yolo] + ([second] if a.ensemble else [])
        patch, hist = run_optimization(scene, yolos, a, device, label=name)
        fc = _final_conf(patch, scene, base_yolo, device)
        rows.append({"method": name, "start_conf": round(base, 4), "final_conf": round(fc, 4),
                     "drop": round(base - fc, 4),
                     "drop_percent": round((base - fc) / base * 100, 1) if base > 0 else 0.0})
        # each method gets: a full-res patterned photo AND the full summary panel
        worn = render_full(patch, scene["orig_bgr"], scene["mask_full"], scene["shade_full"])
        cv2.imwrite(str(out / f"patterned_{name}.png"), worn)
        tile = cv2.resize((patch[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8),
                          (256, 256), interpolation=cv2.INTER_NEAREST)
        save_summary(orig_rgb, cv2.cvtColor(worn, cv2.COLOR_BGR2RGB), tile, base, fc, hist, out,
                     name=f"summary_{name}.png", method=name)

    import csv
    with open(out / "ablation_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print("\n[ablation] comparison:")
    print(f"  {'method':<10} {'start':>6} {'final':>6} {'drop':>6} {'drop%':>7}")
    for r in rows:
        print(f"  {r['method']:<10} {r['start_conf']:>6.3f} {r['final_conf']:>6.3f} "
              f"{r['drop']:>6.3f} {r['drop_percent']:>6.1f}%")

    methods = [r["method"] for r in rows]
    drops = [r["drop_percent"] for r in rows]
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = ["#9a9a94", "#2a78d6", "#1baf7a", "#eb6834"][:len(rows)]
    bars = ax.bar(methods, drops, color=colors, width=0.6)
    ax.bar_label(bars, fmt="%.1f%%", fontsize=11)
    ax.set(ylabel="confidence drop (%)", title=f"Method comparison on one image (start conf {base:.2f})",
           ylim=(0, max(max(drops) * 1.25, 5)))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(out / "ablation_comparison.png", dpi=150); plt.close(fig)
    print("  saved ablation_comparison.png")

    best = max(rows, key=lambda r: r["drop_percent"])["method"]
    json.dump({"results": rows, "best_method": best}, open(out / "ablation_results.json", "w"), indent=2)
    print(f"\nDone. Best method: '{best}'. Table + chart in {out}")


# ============================================================================================
# outputs
# ============================================================================================
def save_outputs(patch, scene, hist, yolo, out, device):
    import torch
    out.mkdir(parents=True, exist_ok=True)
    base = scene["base"]

    # 1) the learned pattern tile on its own
    tile = (patch[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)       # RGB
    cv2.imwrite(str(out / "learned_pattern.png"),
                cv2.cvtColor(cv2.resize(tile, (512, 512), interpolation=cv2.INTER_NEAREST), cv2.COLOR_RGB2BGR))

    # 2) the final confidence (measured on the clean 640 render)
    with torch.no_grad():
        worn640 = render(patch, scene["img"], scene["mask"], scene["shade"], device,
                         np.random.default_rng(0), augment=False)
        final_conf = float(yolo.person_scores(worn640).max())

    # 3) the pattern printed onto the ORIGINAL full-resolution photo (the main returned image)
    worn_bgr = render_full(patch, scene["orig_bgr"], scene["mask_full"], scene["shade_full"])
    cv2.imwrite(str(out / "patterned_photo.png"), worn_bgr)
    orig_rgb = cv2.cvtColor(scene["orig_bgr"], cv2.COLOR_BGR2RGB)
    worn_rgb = cv2.cvtColor(worn_bgr, cv2.COLOR_BGR2RGB)

    # 4) before / after
    fig, ax = plt.subplots(1, 2, figsize=(10, 5.5))
    ax[0].imshow(orig_rgb); ax[0].set_title(f"original\nconf {base:.2f}")
    flag = "  MISSED" if final_conf < DETECT_THRESHOLD else ""
    ax[1].imshow(worn_rgb); ax[1].set_title(f"learned pattern\nconf {final_conf:.2f}{flag}")
    for a in ax:
        a.axis("off")
    fig.suptitle(f"Optimised adversarial patch: {base:.2f} -> {final_conf:.2f}", fontweight="bold")
    fig.tight_layout(); fig.savefig(out / "before_after.png", dpi=140, bbox_inches="tight"); plt.close(fig)

    # 5) training curve
    if hist:
        its = [h["iter"] for h in hist]
        fig, a = plt.subplots(figsize=(7, 4))
        a.plot(its, [h["conf"] for h in hist], "o-", color="#2a78d6")
        a.axhline(DETECT_THRESHOLD, color="red", ls="--", label=f"cutoff {DETECT_THRESHOLD}")
        a.set(xlabel="iteration", ylabel="YOLO person confidence",
              title="Confidence during optimisation"); a.legend()
        fig.tight_layout(); fig.savefig(out / "training_curve.png", dpi=140); plt.close(fig)

    # 6) the combined, poster-ready panel
    save_summary(orig_rgb, worn_rgb, cv2.resize(tile, (256, 256), interpolation=cv2.INTER_NEAREST),
                 base, final_conf, hist, out)

    res = {"start_conf": round(base, 4), "final_conf": round(final_conf, 4),
           "drop": round(base - final_conf, 4),
           "drop_percent": round((base - final_conf) / base * 100, 1) if base > 0 else 0.0,
           "still_detected": bool(final_conf >= DETECT_THRESHOLD),
           "images": {"patterned_photo": str(out / "patterned_photo.png"),
                      "learned_pattern": str(out / "learned_pattern.png"),
                      "summary": str(out / "summary.png"),
                      "before_after": str(out / "before_after.png"),
                      "training_curve": str(out / "training_curve.png")}}
    (out / "results.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    print(f"\nDone. Full-res patterned photo + figures in {out}")


def save_summary(orig, worn, pattern, base, final_conf, hist, out, name="summary.png", method=None):
    """A single figure for the poster: before/after photos, the learned pattern,
    the confidence curve, and a before/after bar."""
    import matplotlib.gridspec as gridspec
    fig = plt.figure(figsize=(14, 8))
    gs = gridspec.GridSpec(2, 3, height_ratios=[1.3, 1], hspace=0.32, wspace=0.18)

    ax = fig.add_subplot(gs[0, 0]); ax.imshow(orig); ax.axis("off")
    ax.set_title(f"Original\nYOLO person conf {base:.2f}", fontsize=11)
    flag = "NOT DETECTED" if final_conf < DETECT_THRESHOLD else "still detected"
    ax = fig.add_subplot(gs[0, 1]); ax.imshow(worn); ax.axis("off")
    ax.set_title(f"With adversarial pattern\nYOLO person conf {final_conf:.2f}  ({flag})", fontsize=11)
    ax = fig.add_subplot(gs[0, 2]); ax.imshow(pattern); ax.axis("off")
    ax.set_title("Learned pattern", fontsize=11)

    axc = fig.add_subplot(gs[1, :2])
    if hist:
        its = [h["iter"] for h in hist]
        axc.plot(its, [h["conf"] for h in hist], "o-", color="#2a78d6", lw=2, ms=4)
        axc.axhline(DETECT_THRESHOLD, color="red", ls="--", lw=1.2, label=f"detection cutoff {DETECT_THRESHOLD}")
        axc.set(xlabel="optimisation iteration", ylabel="YOLO person confidence",
                title="Confidence falling during optimisation", ylim=(0, max(1.0, base + 0.05)))
        axc.legend(frameon=False)
    axc.spines[["top", "right"]].set_visible(False)

    axb = fig.add_subplot(gs[1, 2])
    bars = axb.bar(["before", "after"], [base, final_conf], color=["#9a9a94", "#eb6834"], width=0.6)
    axb.axhline(DETECT_THRESHOLD, color="red", ls="--", lw=1.2)
    axb.bar_label(bars, fmt="%.2f", fontsize=10)
    drop_pct = (base - final_conf) / base * 100 if base > 0 else 0
    axb.set(ylim=(0, 1), title=f"Drop: {base - final_conf:.2f}  ({drop_pct:.0f}%)")
    axb.spines[["top", "right"]].set_visible(False)

    title = "Optimised adversarial clothing patch vs YOLOv8n person detection"
    if method:
        title += f"  —  {method}"
    fig.suptitle(title, fontsize=15, fontweight="bold")
    fig.savefig(out / name, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {name}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", required=True)
    ap.add_argument("--out-dir", default="optimised_patch")
    ap.add_argument("--grad-check", action="store_true", help="only test whether YOLO backprop works, then exit")
    ap.add_argument("--ablation", action="store_true",
                    help="run baseline / hinge / nps (/ ensemble) on the same image and compare them")
    ap.add_argument("--iters", type=int, default=150)
    ap.add_argument("--eot-batch", type=int, default=4, help="random transforms averaged per step (lower = faster)")
    ap.add_argument("--patch", type=int, default=128, help="pattern resolution")
    ap.add_argument("--lr", type=float, default=0.03)
    ap.add_argument("--lambda-tv", type=float, default=0.1, help="smoothness; lower = stronger but noisier")
    ap.add_argument("--loss", choices=["topk", "hinge"], default="topk",
                    help="detection loss: topk mean (default) or hinge (push every anchor below the cutoff)")
    ap.add_argument("--nps", action="store_true",
                    help="add a Non-Printability term so the pattern uses printable colours")
    ap.add_argument("--lambda-nps", type=float, default=0.1)
    ap.add_argument("--ensemble", default=None,
                    help="second detector weights (e.g. yolov5su.pt) to attack both at once, tests transferability")
    ap.add_argument("--region", choices=["clothes", "person"], default="clothes")
    ap.add_argument("--weights", default="yolov8n.pt")
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--device", default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import torch
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[init] device={device}")

    if args.grad_check:
        grad_check(DiffYOLO(args.weights, device), device)
        return

    if args.ablation:
        ablation(args, device)
        return

    patch, scene, hist, yolo = optimise(args, device)
    save_outputs(patch, scene, hist, yolo, Path(args.out_dir), device)


if __name__ == "__main__":
    main()