import argparse
import csv
import json
from collections import deque
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from algorithms import (
    DIRECTIONS, belief_propagation, colorize, gaussian, grayscale, grow,
    mean_shift, otsu, threshold,
)


def adaptive_grow(gray, seeds, tolerance):
    h, w = gray.shape
    labels = np.full((h, w), -1, dtype=np.int32)
    totals, counts = [], []
    frontier = deque()

    def start(y, x):
        label = len(counts)
        labels[y, x] = label
        totals.append(int(gray[y, x]))
        counts.append(1)
        frontier.append((y, x, label))

    def expand():
        while frontier:
            y, x, label = frontier.popleft()
            for dy, dx in DIRECTIONS:
                ny, nx = y + dy, x + dx
                if not (0 <= ny < h and 0 <= nx < w and labels[ny, nx] < 0):
                    continue
                value = int(gray[ny, nx])
                if abs(value - totals[label] / counts[label]) <= tolerance:
                    labels[ny, nx] = label
                    totals[label] += value
                    counts[label] += 1
                    frontier.append((ny, nx, label))

    for y, x in seeds:
        start(y, x)
    expand()
    for y, x in np.argwhere(labels < 0):
        if labels[y, x] < 0:
            start(y, x)
            expand()
    return labels


def adjusted_rand(first, second):
    first = np.unique(first, return_inverse=True)[1].ravel()
    second = np.unique(second, return_inverse=True)[1].ravel()
    counts = np.unique(np.column_stack((first, second)), axis=0, return_counts=True)[1]

    def pairs(counts):
        counts = counts.astype(float)
        return float(np.sum(counts*(counts-1)/2))

    total = first.size*(first.size-1)/2
    if total == 0:
        return 1.
    same_first = pairs(np.bincount(first))
    same_second = pairs(np.bincount(second))
    expected = same_first*same_second/total
    upper = (same_first + same_second)/2
    return (pairs(counts)-expected)/(upper-expected) if upper != expected else 1.


def summarize(labels, reference):
    counts = np.unique(labels, return_counts=True)[1]
    changes = np.count_nonzero(labels[1:] != labels[:-1])
    changes += np.count_nonzero(labels[:, 1:] != labels[:, :-1])
    return {
        "segments": int(counts.size),
        "largest_segment_px": int(counts.max()),
        "boundary_edges": int(changes),
        "ari_to_reference": adjusted_rand(reference, labels),
    }


def seed_study(gray):
    output = []
    reference = None
    for rng_seed in (11, 23, 47, 101):
        rng = np.random.default_rng(rng_seed)
        seeds = np.column_stack(np.unravel_index(
            np.sort(rng.choice(gray.size, size=min(6, gray.size), replace=False)), gray.shape))
        labels = adaptive_grow(gray, seeds, tolerance=22)
        if reference is None:
            reference = labels
        preview = Image.fromarray(colorize(labels))
        draw = ImageDraw.Draw(preview)
        for y, x in seeds:
            draw.ellipse((x-3, y-3, x+3, y+3), fill="white", outline="black")
        metrics = {"rng_seed": rng_seed, "tolerance": 22, "seeds_yx": seeds.tolist(),
                   "segment_areas_px": np.bincount(labels.ravel()).tolist()}
        output.append((f"seed_{rng_seed}", labels, preview, metrics | summarize(labels, reference)))
    return output


def mean_shift_study(rgb, gray):
    local_mean = gaussian(gray, 2)
    variance = gaussian(gray.astype(float)**2, 2) - local_mean**2
    texture = np.stack((local_mean, 2*np.sqrt(np.maximum(variance, 0))), axis=-1).clip(0, 255)
    settings = [
        ("base", 12, 40, 20, "cube", "rgb"),
        ("small_window", 12, 22, 20, "cube", "rgb"),
        ("large_window", 12, 75, 20, "cube", "rgb"),
        ("coarse_histogram", 5, 40, 20, "cube", "rgb"),
        ("small_merge", 12, 40, 4, "cube", "rgb"),
        ("large_merge", 12, 40, 75, "cube", "rgb"),
        ("ball", 12, 40, 20, "ball", "rgb"),
        ("weighted_ball", 12, 40, 20, "epanechnikov", "rgb"),
        ("local_texture", 12, 40, 20, "cube", "mean_std"),
    ]
    results = []
    reference = None
    for name, bins, bandwidth, merge, profile, features in settings:
        start = perf_counter()
        classes, info = mean_shift(rgb if features == "rgb" else texture,
                                   bins, bandwidth, merge, profile=profile)
        labels = grow(classes)
        elapsed = perf_counter()-start
        if reference is None:
            reference = labels
        metrics = dict(bins=bins, bandwidth=bandwidth, merge=merge,
                       profile=profile, features=features, seconds=elapsed)
        results.append((name, labels, None, metrics | info | summarize(labels, reference)))
    return results


def bp_study(gray):
    cases = [
        ("base", {}),
        ("absolute_data", {"unary": "absolute"}),
        ("no_smoothing", {"smooth": 0}),
        ("strong_smoothing", {"smooth": .3}),
        ("edge_aware", {"contrast": 18}),
        ("loose_tolerance", {"tol": .05}),
        ("fixed_5_iterations", {"tol": 0, "max_iter": 5}),
    ]
    results = []
    reference = None
    for name, override in cases:
        params = dict(levels=[32, 96, 160, 224], smooth=.15, max_iter=40, tol=1e-4,
                      damping=.5, unary="squared", contrast=None)
        params.update(override)
        start = perf_counter()
        classes, info = belief_propagation(gray, **params)
        elapsed = perf_counter()-start
        labels = grow(classes)
        if reference is None:
            reference = labels
        metrics = params | info | summarize(labels, reference)
        metrics.update(seconds=elapsed, classes_used=int(np.unique(classes).size),
                       class_agreement=float(np.mean(classes == reference_classes))
                       if results else 1.)
        if not results:
            reference_classes = classes
        results.append((name, labels, None, metrics))
    return results


def optimization_study(gray):
    results = []
    reference = None
    for schedule in ("sync", "red_black"):
        times = []
        for _ in range(5):
            start = perf_counter()
            classes, info = belief_propagation(gray, max_iter=60, schedule=schedule)
            times.append(perf_counter()-start)
        labels = grow(classes)
        if reference is None:
            reference, reference_classes, baseline = labels, classes, median(times)
        info.update(median_seconds=median(times), all_seconds=times,
                    speedup=baseline/median(times),
                    class_agreement=float(np.mean(classes == reference_classes)))
        results.append((schedule, labels, None, info | summarize(labels, reference)))
    return results


def compare_opencv(rgb, gray, directory, manual):
    import cv2

    manual_own = threshold(gray, manual)
    _, manual_cv = cv2.threshold(gray, manual, 255, cv2.THRESH_BINARY)
    own_t = otsu(gray)
    cv_t, cv_otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    own_otsu = threshold(gray, own_t)

    classes = gray.astype(int)//32
    own_regions = grow(classes)
    cv_regions = np.zeros(gray.shape, dtype=np.int32)
    offset = 0
    for value in np.unique(classes):
        n, regions = cv2.connectedComponents((classes == value).astype(np.uint8), connectivity=4)
        foreground = regions > 0
        cv_regions[foreground] = regions[foreground] - 1 + offset
        offset += n-1

    float_gray = gray.astype(np.float64)
    own_blur = gaussian(float_gray, 1)
    cv_blur = cv2.GaussianBlur(float_gray, (7, 7), 1, borderType=cv2.BORDER_REFLECT_101)

    color_classes, _ = mean_shift(rgb, bins=12, bandwidth=40, merge=20, profile="ball")
    totals = np.stack([np.bincount(color_classes.ravel(), weights=rgb[..., c].ravel())
                       for c in range(3)], axis=1)
    centers = np.rint(totals / np.bincount(color_classes.ravel())[:, None]).astype(np.uint8)
    own_filtered = centers[color_classes]
    cv_filtered = cv2.pyrMeanShiftFiltering(rgb, sp=16, sr=40, maxLevel=0)

    views = {
        "manual_own": manual_own, "manual_opencv": manual_cv, "otsu_own": own_otsu,
        "otsu_opencv": cv_otsu, "growing_own": colorize(own_regions),
        "components_opencv": colorize(cv_regions),
        "gaussian_own": np.rint(own_blur).astype(np.uint8),
        "gaussian_opencv": np.rint(cv_blur).astype(np.uint8),
        "mean_shift_own": own_filtered, "mean_shift_opencv": cv_filtered,
    }
    directory.mkdir(parents=True, exist_ok=True)
    for name, array in views.items():
        Image.fromarray(array).save(directory/f"{name}.png")
    montage([(name, Image.fromarray(array)) for name, array in views.items()],
            directory/"comparison.jpg")
    metrics = {
        "opencv_version": cv2.__version__,
        "manual_threshold": manual, "manual_mask_difference_px": int(np.count_nonzero(manual_own != manual_cv)),
        "otsu_own_threshold": own_t, "otsu_opencv_threshold": cv_t,
        "otsu_mask_difference_px": int(np.count_nonzero(own_otsu != cv_otsu)),
        "own_components": int(own_regions.max()+1), "opencv_components": offset,
        "components_ari": adjusted_rand(own_regions, cv_regions),
        "gaussian_max_absolute_difference": float(np.max(np.abs(own_blur - cv_blur))),
        "mean_shift_rgb_mae": float(np.mean(np.abs(own_filtered.astype(float) - cv_filtered))),
    }
    (directory/"metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")


def montage(views, path):
    cols = min(len(views), 4)
    width, height = 260, 200
    canvas = Image.new("RGB", (cols*width, ((len(views)+cols-1)//cols)*height), "white")
    draw = ImageDraw.Draw(canvas)
    for index, (name, view) in enumerate(views):
        x, y = index % cols * width, index // cols * height
        view = ImageOps.contain(view.convert("RGB"), (width-12, height-28))
        canvas.paste(view, (x+(width-view.width)//2, y+24))
        draw.text((x+8, y+5), name, fill="black")
    canvas.save(path, quality=93)


def save_results(directory, cases):
    directory.mkdir(parents=True, exist_ok=True)
    rows, views = [], []
    for name, labels, preview, metrics in cases:
        if preview is None:
            preview = Image.fromarray(colorize(labels))
        preview.save(directory/f"{name}.png")
        np.save(directory/f"{name}_labels.npy", labels)
        views.append((name, preview))
        rows.append({"case": name} | metrics)
    montage(views, directory/"comparison.jpg")
    (directory/"metrics.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    flat = [{k: v for k, v in row.items() if not isinstance(v, (list, dict))}
            for row in rows]
    with (directory/"metrics.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(dict.fromkeys(k for row in flat for k in row)))
        writer.writeheader()
        writer.writerows(flat)


def demo_image():
    y, x = np.indices((96, 144))
    rgb = np.stack((30 + .62*x, 42 + .49*x, 55 + .47*x), axis=-1)
    circle = (x-46)**2 + (y-47)**2 < 26**2
    rgb[circle] = np.stack((130 + .6*x, 90 + .5*x, 45 + .45*x), axis=-1)[circle]
    rect = (x >= 82) & (x < 131) & (y >= 25) & (y < 76)
    pattern = 15*np.where((x//5 + y//5) % 2, -1, 1)
    rgb[rect] = np.stack((70 + pattern, 124 + pattern, 170 + pattern), axis=-1)[rect]
    return np.clip(rgb + np.random.default_rng(9).normal(0, 5, rgb.shape), 0, 255).astype(np.uint8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", nargs="?", help="Зображення. Без шляху використовується демо.")
    parser.add_argument("--output", default="extra_results")
    parser.add_argument("--tasks", nargs="+", type=int, choices=[1,2,3,4,6], default=[1,2,3,4,6])
    parser.add_argument("--max-size", type=int, default=160)
    parser.add_argument("--manual", type=int, default=128)
    args = parser.parse_args()
    if args.max_size < 1 or not 0 <= args.manual <= 255:
        parser.error("Потрібні додатний --max-size та --manual у межах 0..255.")
    directory = Path(args.output)
    directory.mkdir(parents=True, exist_ok=True)
    if args.image:
        with Image.open(args.image) as image:
            source = ImageOps.exif_transpose(image).convert("RGB")
    else:
        source = Image.fromarray(demo_image())
    source.thumbnail((args.max_size, args.max_size), Image.Resampling.LANCZOS)
    source.save(directory/"input.png")
    rgb = np.array(source)
    gray = grayscale(rgb)
    if 1 in args.tasks:
        save_results(directory/"01_random_seeds", seed_study(gray))
    if 2 in args.tasks:
        save_results(directory/"02_mean_shift", mean_shift_study(rgb, gray))
    if 3 in args.tasks:
        save_results(directory/"03_belief_propagation", bp_study(gray))
    if 4 in args.tasks:
        save_results(directory/"04_red_black", optimization_study(gray))
    if 6 in args.tasks:
        compare_opencv(rgb, gray, directory/"06_opencv", args.manual)
    print(directory.resolve())


if __name__ == "__main__":
    main()
