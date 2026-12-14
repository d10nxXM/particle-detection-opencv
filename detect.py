from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import cv2
import numpy as np

PARAMS = dict(
    w_g=0.03,
    w_b=0.045,
    sigma=2.0,
    crack_sigma=2.5,
    crack_r=7,
    crack_t=0.4,
    p_min=8.3,
    neck=0.48,
    size_exp=0.95,
    k_hull=0.6,
    hull0=0.35,
    k_dark=0.35,
    dark0=0.4,
    k_ratio=0.05,
    cut_width=2,
    min_area=100,
)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
K3 = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))


def fine_otsu(feat: np.ndarray, step: float = 0.1) -> float:
    nb = int(round(256 / step))
    hist = np.histogram(feat, bins=nb, range=(0, 256))[0].astype(np.float64)
    centre = (np.arange(nb) + 0.5) * step
    w = np.cumsum(hist)
    m = np.cumsum(hist * centre)
    with np.errstate(divide="ignore", invalid="ignore"):
        between = (m[-1] * w / w[-1] - m) ** 2 / (w * (w[-1] - w))
    between[~np.isfinite(between)] = 0
    return (int(np.argmax(between)) + 1) * step


def particle_mask(img: np.ndarray, p: dict):
    b, g, r = cv2.split(img.astype(np.float32))
    raw = (r + p["w_g"] * g + p["w_b"] * b) / (1.0 + p["w_g"] + p["w_b"])
    feat = cv2.GaussianBlur(raw, (0, 0), p["sigma"])
    thr = fine_otsu(feat)
    _, mask = cv2.threshold(feat, thr, 255, cv2.THRESH_BINARY)
    return mask.astype(np.uint8), feat - thr, raw


def remove_cracks(mask: np.ndarray, margin: np.ndarray, raw: np.ndarray, p: dict) -> np.ndarray:
    if p["crack_t"] <= 0:
        return mask
    smooth = cv2.GaussianBlur(raw, (0, 0), p["crack_sigma"])
    r = int(p["crack_r"])
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    blackhat = cv2.morphologyEx(smooth, cv2.MORPH_BLACKHAT, kernel)
    contrast = cv2.mean(margin, mask)[0] - cv2.mean(margin, cv2.bitwise_not(mask))[0]
    _, cracks = cv2.threshold(blackhat, p["crack_t"] * contrast, 255, cv2.THRESH_BINARY)
    return cv2.bitwise_and(mask, cv2.bitwise_not(cracks.astype(np.uint8)))


def ascent_basins(dist: np.ndarray) -> np.ndarray:
    h, w = dist.shape
    d = dist + 1e-3 * cv2.GaussianBlur(dist, (0, 0), 1.5)
    d[dist <= 0] = 0
    padded = cv2.copyMakeBorder(d, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    index = np.arange(h * w, dtype=np.int64).reshape(h, w)
    best, pointer = d.copy(), index.copy()
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            neighbour = padded[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
            better = neighbour > best
            best = np.where(better, neighbour, best)
            pointer = np.where(better, index + dy * w + dx, pointer)
    pointer = pointer.ravel()
    while True:
        nxt = pointer[pointer]
        if np.array_equal(nxt, pointer):
            break
        pointer = nxt
    fg = (dist > 0).ravel()
    _, compact = np.unique(pointer[fg], return_inverse=True)
    labels = np.zeros(h * w, np.int32)
    labels[fg] = compact + 1
    return labels.reshape(h, w)


def basin_table(labels: np.ndarray, dist: np.ndarray, margin: np.ndarray):
    n = int(labels.max()) + 1
    ys, xs = np.nonzero(labels)
    lv = labels[ys, xs]
    order = np.argsort(lv, kind="stable")
    ys, xs, lv = ys[order], xs[order], lv[order]
    start = np.concatenate([[0], np.flatnonzero(np.diff(lv)) + 1])
    end = np.concatenate([start[1:], [lv.size]])
    ids = lv[start]
    area = np.zeros(n)
    peak = np.zeros(n)
    msum = np.zeros(n)
    area[ids] = end - start
    peak[ids] = np.maximum.reduceat(dist[ys, xs], start)
    msum[ids] = np.add.reduceat(margin[ys, xs].astype(np.float64), start)
    pts = np.stack([xs, ys], axis=1).astype(np.int32)
    hulls: list = [None] * n
    for s, e, i in zip(start, end, ids):
        hulls[i] = cv2.convexHull(pts[s:e]).reshape(-1, 2)
    return area, peak, msum, hulls


def adjacency(labels: np.ndarray, dist: np.ndarray, margin: np.ndarray):
    n = int(labels.max()) + 1
    h, w = labels.shape
    keys, sad, feat = [], [], []
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        if dx >= 0:
            s1 = (slice(0, h - dy), slice(0, w - dx))
            s2 = (slice(dy, h), slice(dx, w))
        else:
            s1 = (slice(0, h - dy), slice(-dx, w))
            s2 = (slice(dy, h), slice(0, w + dx))
        l1, l2 = labels[s1], labels[s2]
        sel = (l1 != l2) & (l1 > 0) & (l2 > 0)
        a, b = l1[sel].astype(np.int64), l2[sel].astype(np.int64)
        keys.append(np.minimum(a, b) * n + np.maximum(a, b))
        sad.append(np.minimum(dist[s1][sel], dist[s2][sel]))
        feat.append(np.minimum(margin[s1][sel], margin[s2][sel]))
    keys, sad, feat = np.concatenate(keys), np.concatenate(sad), np.concatenate(feat)
    if keys.size == 0:
        z = np.zeros(0, np.int64)
        return z, z, np.zeros(0), np.zeros(0)
    order = np.argsort(keys, kind="stable")
    keys, sad, feat = keys[order], sad[order], feat[order].astype(np.float64)
    start = np.concatenate([[0], np.flatnonzero(np.diff(keys)) + 1])
    count = np.diff(np.concatenate([start, [keys.size]]))
    return (keys[start] // n, keys[start] % n,
            np.maximum.reduceat(sad, start), np.add.reduceat(feat, start) / count)


def hull_area(hull: np.ndarray) -> float:
    if len(hull) < 3:
        return float(len(hull))
    c = hull.reshape(-1, 1, 2)
    return cv2.contourArea(c) + cv2.arcLength(c, True) / 2 + 1


def merge_basins(area, peak, msum, hulls, pair_a, pair_b, saddle, bmargin, contrast, p):
    n = len(area)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    area, peak, msum = area.copy(), peak.copy(), msum.copy()
    hulls = list(hulls)
    harea = [hull_area(hh) if hh is not None else 1.0 for hh in hulls]
    log_neck = math.log(p["neck"])

    for i in np.argsort(-saddle, kind="stable"):
        ra, rb = find(int(pair_a[i])), find(int(pair_b[i]))
        if ra == rb:
            continue
        if peak[ra] < peak[rb]:
            ra, rb = rb, ra
        s, p1, p2 = float(saddle[i]), peak[ra], peak[rb]
        union = None
        merge = True
        if p2 >= p["p_min"] and s < 0.97 * p2:
            union = cv2.convexHull(np.vstack([hulls[ra], hulls[rb]])).reshape(-1, 2)
            union_area = hull_area(union)
            concavity = (union_area - harea[ra] - harea[rb]) / min(harea[ra], harea[rb])
            darkness = (min(msum[ra] / area[ra], msum[rb] / area[rb]) - bmargin[i]) / contrast
            limit = (log_neck + math.log(p2) + (p["size_exp"] - 1.0) * math.log(p2 / 15.0)
                     + p["k_hull"] * max(-1.0, min(1.0, concavity - p["hull0"]))
                     + p["k_dark"] * max(-1.0, min(1.0, darkness - p["dark0"]))
                     + p["k_ratio"] * math.log(p1 / p2))
            merge = math.log(s + 1e-6) >= limit
        if merge:
            if union is None:
                union = cv2.convexHull(np.vstack([hulls[ra], hulls[rb]])).reshape(-1, 2)
                union_area = hull_area(union)
            parent[rb] = ra
            area[ra] += area[rb]
            msum[ra] += msum[rb]
            hulls[ra], harea[ra], hulls[rb] = union, union_area, None
    return np.array([find(i) for i in range(n)])


def particle_labels(basins: np.ndarray, root: np.ndarray, mask: np.ndarray, p: dict) -> np.ndarray:
    lab = root[basins].astype(np.float32)
    todo = (lab == 0) & (mask > 0)
    for _ in range(12):
        grown = cv2.dilate(lab, K3)
        upd = todo & (lab == 0) & (grown > 0)
        if not upd.any():
            break
        lab[upd] = grown[upd]
    out = lab > 0
    out &= cv2.dilate(lab, K3) == lab
    if p["cut_width"] >= 2:
        big = np.where(lab > 0, lab, np.float32(1e9))
        out &= cv2.erode(big, K3) == lab
    return out.astype(np.uint8) * 255


def measure(binary: np.ndarray, p: dict) -> list[dict]:
    n, lab, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    rows = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < p["min_area"]:
            continue
        region = cv2.compare(lab[y:y + h, x:x + w], int(i), cv2.CMP_EQ)
        contours, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        (cx, cy), (bw, bh), ang = cv2.minAreaRect(np.vstack(contours))
        if bw < bh:
            bw, bh, ang = bh, bw, ang + 90.0
        rows.append(dict(centroid_x=cx + x, centroid_y=cy + y, area_px=int(area),
                         major_axis_px=bw, minor_axis_px=bh, orientation_deg=ang % 180.0))
    return rows


def detect(img: np.ndarray, p: dict = PARAMS) -> list[dict]:
    mask, margin, raw = particle_mask(img, p)
    core = remove_cracks(mask, margin, raw, p)
    dist = cv2.distanceTransform(core, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    basins = ascent_basins(dist)
    area, peak, msum, hulls = basin_table(basins, dist, margin)
    pair_a, pair_b, saddle, bmargin = adjacency(basins, dist, margin)
    contrast = cv2.mean(margin, mask)[0]
    root = merge_basins(area, peak, msum, hulls, pair_a, pair_b, saddle, bmargin, contrast, p)
    return measure(particle_labels(basins, root, mask, p), p)


def write_csv(path: Path, rows: list[dict]) -> None:
    cols = ["centroid_x", "centroid_y", "area_px",
            "major_axis_px", "minor_axis_px", "orientation_deg"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows:
            w.writerow([f"{r['centroid_x']:.2f}", f"{r['centroid_y']:.2f}",
                        r["area_px"], f"{r['major_axis_px']:.2f}",
                        f"{r['minor_axis_px']:.2f}", f"{r['orientation_deg']:.2f}"])


def draw(img: np.ndarray, rows: list[dict]) -> np.ndarray:
    vis = img.copy()
    for r in rows:
        box = cv2.boxPoints(((r["centroid_x"], r["centroid_y"]),
                             (r["major_axis_px"], r["minor_axis_px"]),
                             r["orientation_deg"]))
        cv2.polylines(vis, [np.round(box).astype(np.int32)], True, (0, 255, 0), 2)
    return vis


def main() -> int:
    ap = argparse.ArgumentParser(description="Detekcija cestica -> CSV")
    ap.add_argument("images_dir", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--viz", type=Path, default=None,
                    help="folder za slike sa iscrtanim detekcijama")
    args = ap.parse_args()

    files = sorted(f for f in args.images_dir.iterdir() if f.suffix.lower() in IMAGE_EXTS)
    if not files:
        print(f"Nema slika u {args.images_dir}", file=sys.stderr)
        return 2
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.viz:
        args.viz.mkdir(parents=True, exist_ok=True)
    for f in files:
        img = cv2.imread(str(f), cv2.IMREAD_COLOR)
        if img is None:
            print(f"Ne mogu da ucitam {f}", file=sys.stderr)
            continue
        rows = detect(img)
        write_csv(args.out_dir / f"{f.stem}.csv", rows)
        if args.viz:
            cv2.imwrite(str(args.viz / f"{f.stem}.jpg"), draw(img, rows))
        print(f"{f.name}: {len(rows)} cestica")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
