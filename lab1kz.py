from __future__ import annotations
import argparse
import csv
import math
from pathlib import Path
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
def u8(a: np.ndarray) -> np.ndarray:
    return np.clip(a, 0, 255).astype(np.uint8)
def read_gray(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Не вдалося прочитати зображення: {path}")
    return img
def save(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), u8(image)):
        raise OSError(f"Не вдалося зберегти {path}")
def montage(path: Path, items: list[tuple[str, np.ndarray]], cols: int = 3) -> None:
    rows = math.ceil(len(items) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4 * rows), squeeze=False)
    for ax in axes.flat:
     ax.axis("off")
    for ax, (title, img) in zip(axes.flat, items):
        ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        ax.set_title(title)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
def histograma(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    hist = np.bincount(img.ravel(), minlength=256)
    cdf = hist.cumsum()
    nonzero = cdf[cdf > 0]
    if nonzero.size == 0 or cdf[-1] == nonzero[0]:
        return img.copy(), hist
    lut = np.round((cdf - nonzero[0]) * 255 / (cdf[-1] - nonzero[0]))
    lut = u8(lut)
    return lut[img], hist
def save_histograms(path: Path, before: np.ndarray, after: np.ndarray) -> None:
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].hist(before.ravel(), bins=256, range=(0, 256), color="black")
    ax[0].set_title("Before")
    ax[1].hist(after.ravel(), bins=256, range=(0, 256), color="black")
    ax[1].set_title("After")
    for a in ax:
        a.set(xlabel="Brightness", ylabel="Amount", xlim=(0, 255))
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
def scaling(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    x, y = source.astype(np.float64), target.astype(np.float64)
    mx, sx = x.mean(), x.std()
    my, sy = y.mean(), y.std()
    if sx < 1e-12:
        return np.full_like(source, np.rint(np.clip(my, 0, 255)), dtype=np.uint8)
    return np.clip(np.rint((x - mx) * (sy / sx) + my), 0, 255).astype(np.uint8)
def operator(img: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    kernel = np.asarray(kernel, dtype=np.float64)
    if kernel.ndim != 2 or min(kernel.shape) < 1:
        raise ValueError("This isn't the Matrix.")
    ph, pw = kernel.shape[0] // 2, kernel.shape[1] // 2
    padded = cv2.copyMakeBorder(img.astype(np.float64), ph, ph, pw, pw,
                                cv2.BORDER_REFLECT_101)
    out = np.zeros(img.shape, np.float64)
    for i in range(kernel.shape[0]):
        for j in range(kernel.shape[1]):
            out += kernel[i, j] * padded[i:i + img.shape[0], j:j + img.shape[1]]
    return out
def normalize_abs(a: np.ndarray) -> np.ndarray:
    a = np.abs(a.astype(np.float64))
    return u8(a * 255 / a.max()) if a.max() > 0 else np.zeros(a.shape, np.uint8)
def noise(img: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    return u8(img.astype(float) + rng.normal(0, sigma, img.shape))
def salt_pepper(img: np.ndarray, amount: float, rng: np.random.Generator) -> np.ndarray:
    out = img.copy()
    r = rng.random(img.shape)
    out[r < amount / 2] = 0
    out[(r >= amount / 2) & (r < amount)] = 255
    return out
def rect_filt(img: np.ndarray, ksize: int = 5) -> np.ndarray:
    kernel = np.ones((ksize, ksize), np.float64) / (ksize * ksize)
    return u8(operator(img, kernel))
def med_filt(img: np.ndarray, ksize: int = 5) -> np.ndarray:
    return cv2.medianBlur(img, ksize)
def gaus_filt(img: np.ndarray, ksize: int = 5, sigma: float = 1.2) -> np.ndarray:
    return cv2.GaussianBlur(img, (ksize, ksize), sigmaX=sigma,
                            borderType=cv2.BORDER_REFLECT_101)
def sigma_filt(img: np.ndarray, ksize: int = 5, sigma: float = 20.0) -> np.ndarray:
    p = ksize // 2
    padded = cv2.copyMakeBorder(img, p, p, p, p, cv2.BORDER_REFLECT_101)
    out = np.empty_like(img, dtype=np.float64)
    for y in range(img.shape[0]):
        for x in range(img.shape[1]):
            window = padded[y:y + ksize, x:x + ksize].astype(float)
            center = float(img[y, x])
            selected = window[np.abs(window - center) <= sigma]
            out[y, x] = selected.mean() if selected.size else center
    return u8(out)
def mse(reference: np.ndarray, test: np.ndarray) -> float:
    return float(np.mean((reference.astype(float) - test.astype(float)) ** 2))
def psnr(reference: np.ndarray, test: np.ndarray) -> float:
    e = mse(reference, test)
    return float("inf") if e == 0 else 10 * math.log10(255 * 255 / e)
def unsharp_mask(img: np.ndarray, amount: float = 1.5, ksize: int = 5,
                 sigma: float = 1.2, method: str = "gaussian") -> np.ndarray:
    if method == "median":
        blurred = med_filt(img, ksize)
    elif method == "rectangle":
        blurred = rect_filt(img, ksize)
    else:
        blurred = gaus_filt(img, ksize, sigma)
    mask = img.astype(float) - blurred.astype(float)
    return u8(img.astype(float) + amount * mask)
def edge_responses(img: np.ndarray) -> dict[str, np.ndarray]:
    f = img.astype(np.float64)
    dx = operator(img, np.array([[-1, 0, 1]], float) / 2)
    dy = operator(img, np.array([[-1], [0], [1]], float) / 2)
    sx = cv2.Sobel(f, cv2.CV_64F, 1, 0, ksize=3)
    sy = cv2.Sobel(f, cv2.CV_64F, 0, 1, ksize=3)
    shx = cv2.Scharr(f, cv2.CV_64F, 1, 0)
    shy = cv2.Scharr(f, cv2.CV_64F, 0, 1)
    return {
        "discrete_derivative": np.hypot(dx, dy),
        "sobel": np.hypot(sx, sy),
        "scharr": np.hypot(shx, shy),
        "laplacian": np.abs(cv2.Laplacian(f, cv2.CV_64F, ksize=3)),
    }
def edge_agreement(edges: np.ndarray, reference: np.ndarray) -> float:
    predicted = edges > 0
    if not reference.any():
        return 1.0 if not predicted.any() else 0.0
    if not predicted.any():
        return 0.0
    kernel = np.ones((3, 3), np.uint8)
    near_reference = cv2.dilate(reference.astype(np.uint8), kernel) > 0
    near_predicted = cv2.dilate(predicted.astype(np.uint8), kernel) > 0
    precision = np.count_nonzero(predicted & near_reference) / np.count_nonzero(predicted)
    recall = np.count_nonzero(reference & near_predicted) / np.count_nonzero(reference)
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0
def compare_edge_detectors(img: np.ndarray, out: Path) -> None:
    responses = edge_responses(img)
    d = responses["discrete_derivative"]
    s = responses["sobel"]
    dn = d / d.max() if d.max() else d
    sn = s / s.max() if s.max() else s
    consensus = np.minimum(dn, sn)
    positive = consensus[consensus > 0]
    reference = (consensus > np.percentile(positive, 85)) if positive.size else np.zeros(img.shape, bool)
    save(out / "06_reference_heuristic.png", reference.astype(np.uint8) * 255)
    variants = []
    for method, response in responses.items():
        values = response[response > 0]
        for percentile in (60, 75, 85, 92, 97):
            threshold = float(np.percentile(values, percentile)) if values.size else 0.0
            result = (response > threshold).astype(np.uint8) * 255
            variants.append((method, f"p{percentile}", threshold, "", result))
    for low, high in ((25, 75), (50, 100), (50, 150),
                      (75, 150), (100, 200), (150, 250)):
        variants.append(("canny", f"{low}-{high}", low, high,
                         cv2.Canny(img, low, high)))
    best = {}
    rows = []
    for method, label, low, high, result in variants:
        score = edge_agreement(result, reference)
        rows.append((method, label, low, high, int(np.count_nonzero(result)), score))
        if method not in best or score > best[method][0]:
            best[method] = (score, label, result.copy())
    with (out / "06_threshold_comparison.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["method", "threshold_variant", "threshold_low", "threshold_high",
                    "edge_pixels", "heuristic_F1"])
        for method, label, low, high, count, score in rows:
            w.writerow([method, label, f"{low:.4f}" if isinstance(low, float) else low,
                        high, count, f"{score:.4f}"])
    with (out / "06_best_thresholds.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["method", "threshold_variant", "heuristic_F1"])
        for method, (score, label, _) in best.items():
            w.writerow([method, label, f"{score:.4f}"])
    for method in best:
        examples = [("Original", img)]
        for name, label, _, _, result in variants:
            if name == method:
                examples.append((f"{method} {label}", result))
        montage(out / f"06_{method}_thresholds.png", examples)
        save(out / f"06_{method}_best.png", best[method][2])
    montage(out / "06_edge_detectors.png",
            [("Original", img)] + [(f"{method}: {label}", result)
                                   for method, (_, label, result) in best.items()], 3)
def draw_points(img: np.ndarray, points: list[tuple[int, int]], color=(0, 0, 255)) -> np.ndarray:
    out = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    for x, y in points:
        cv2.circle(out, (x, y), 3, color, 1, cv2.LINE_AA)
    return out
def harris_points(img: np.ndarray, block_size: int, ksize: int, k: float,
                  threshold_ratio: float) -> list[tuple[int, int]]:
    response = cv2.cornerHarris(np.float32(img), block_size, ksize, k)
    maximum = float(response.max())
    if maximum <= 0:
        return []
    mask = (response > threshold_ratio * maximum).astype(np.uint8)
    n, _, _, centroids = cv2.connectedComponentsWithStats(mask)
    return [(round(x), round(y)) for x, y in centroids[1:]] if n > 1 else []
def fast_points(img: np.ndarray, threshold: int, arc: str) -> list[tuple[int, int]]:
    types = {"5_8": cv2.FAST_FEATURE_DETECTOR_TYPE_5_8,
             "7_12": cv2.FAST_FEATURE_DETECTOR_TYPE_7_12,
             "9_16": cv2.FAST_FEATURE_DETECTOR_TYPE_9_16}
    detector = cv2.FastFeatureDetector_create(threshold=threshold,
                                               nonmaxSuppression=True, type=types[arc])
    return [(round(k.pt[0]), round(k.pt[1])) for k in detector.detect(img, None)]
def corner_repeatability(points: list[tuple[int, int]],
                         altered: list[tuple[int, int]], shape: tuple[int, int]) -> float:
    if not points or not altered:
        return 0.0
    h, w = shape
    first = np.zeros((h, w), np.uint8)
    second = np.zeros_like(first)
    for x, y in points:
        first[y, x] = 1
    for x, y in altered:
        second[y, x] = 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    near_first = cv2.dilate(first, kernel)
    near_second = cv2.dilate(second, kernel)
    precision = sum(bool(near_second[y, x]) for x, y in points) / len(points)
    recall = sum(bool(near_first[y, x]) for x, y in altered) / len(altered)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return f1 * min(1.0, len(points) / 10) * min(1.0, 0.02 * h * w / len(points))
def compare_corner_detectors(img: np.ndarray, out: Path) -> None:
    rng = np.random.default_rng(321)
    altered = u8(img.astype(float) + rng.normal(0, 3, img.shape))
    trials = []
    best = {}
    for block_size in (2, 3, 4):
        for ksize in (3, 5):
            for k in (0.04, 0.06):
                for ratio in (0.005, 0.01, 0.03):
                    params = (block_size, ksize, k, ratio)
                    points = harris_points(img, *params)
                    perturbed = harris_points(altered, *params)
                    score = corner_repeatability(points, perturbed, img.shape)
                    trials.append(("Harris", params, points, score))
                    if "Harris" not in best or score > best["Harris"][2]:
                        best["Harris"] = (params, points, score)
    for arc in ("5_8", "7_12", "9_16"):
        for threshold in (10, 25, 40):
            params = (threshold, arc)
            points = fast_points(img, *params)
            perturbed = fast_points(altered, *params)
            score = corner_repeatability(points, perturbed, img.shape)
            trials.append(("FAST", params, points, score))
            if "FAST" not in best or score > best["FAST"][2]:
                best["FAST"] = (params, points, score)
    with (out / "07_corner_counts.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["method", "parameters", "corner_count", "repeatability_score", "best"])
        for method, params, points, score in trials:
            w.writerow([method, str(params), len(points), f"{score:.4f}",
                        params == best[method][0]])
    with (out / "07_best_parameters.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["method", "parameters", "corner_count", "repeatability_score"])
        for method, (params, points, score) in best.items():
            w.writerow([method, str(params), len(points), f"{score:.4f}"])
    selected = [("Original", img)]
    for method, (params, points, _) in best.items():
        marked = draw_points(img, points, (0, 0, 255) if method == "Harris" else (0, 255, 0))
        save(out / f"07_{method.lower()}_best.png", marked)
        selected.append((f"{method}: {params}, n={len(points)}",
                         cv2.cvtColor(marked, cv2.COLOR_BGR2RGB)))
    montage(out / "07_corner_detectors.png", selected)
    for method in ("Harris", "FAST"):
        items = [("Original", img)]
        for name, params, points, _ in trials:
            if name == method:
                marked = draw_points(img, points)
                items.append((f"{params}, n={len(points)}",
                              cv2.cvtColor(marked, cv2.COLOR_BGR2RGB)))
        montage(out / f"07_{method.lower()}_variants.png", items, 4)
def zero_crossings(response: np.ndarray, threshold: float) -> np.ndarray:
    mx = cv2.dilate(response, np.ones((3, 3), np.uint8))
    mn = cv2.erode(response, np.ones((3, 3), np.uint8))
    return ((mn < 0) & (mx > 0) & ((mx - mn) >= threshold)).astype(np.uint8) * 255
def log_edges(img: np.ndarray, sigma=1.4, threshold=8.0) -> np.ndarray:
    blur = cv2.GaussianBlur(img.astype(float), (0, 0), sigma)
    lap = cv2.Laplacian(blur, cv2.CV_64F, ksize=3)
    return zero_crossings(lap, threshold)
def dog_edges(img: np.ndarray, sigma1=1.0, sigma2=1.6, threshold=6.0) -> np.ndarray:
    f = img.astype(float)
    dog = cv2.GaussianBlur(f, (0, 0), sigma1) - cv2.GaussianBlur(f, (0, 0), sigma2)
    return zero_crossings(dog, threshold)
def adv_save(path, image):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.clip(np.rint(image), 0, 255).astype(np.uint8))
def adv_panel(path, items, cols=4):
    rows = (len(items) + cols - 1) // cols
    fig, ax = plt.subplots(rows, cols, figsize=(4 * cols, 3.7 * rows), squeeze=False)
    for a, (name, image) in zip(ax.ravel(), items):
        a.imshow(image, cmap='gray', vmin=0, vmax=255)
        a.set_title(name, fontsize=9)
        a.axis('off')
    for a in ax.ravel()[len(items):]:
        a.axis('off')
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
def correlate(image, kernel):
    kernel = np.asarray(kernel, np.float64)
    if kernel.ndim != 2 or any(k < 1 or k % 2 == 0 for k in kernel.shape):
        raise ValueError('kernel dimensions must be positive and odd')
    h, w = kernel.shape
    p = cv2.copyMakeBorder(image.astype(np.float64), h//2, h//2, w//2, w//2,
                           cv2.BORDER_REFLECT_101)
    result = np.zeros(image.shape, np.float64)
    for y in range(h):
        for x in range(w):
            result += kernel[y, x] * p[y:y+image.shape[0], x:x+image.shape[1]]
    return result
def equalize(image):
    hist = np.bincount(image.ravel(), minlength=256)
    cdf = hist.cumsum()
    first = cdf[hist > 0][0]
    if cdf[-1] == first:
        return image.copy()
    return np.clip(np.rint((cdf - first)*255/(cdf[-1]-first)), 0, 255).astype(np.uint8)[image]
def median_own(image, k):
    r = k//2
    p = cv2.copyMakeBorder(image, r, r, r, r, cv2.BORDER_REPLICATE)
    stack = np.stack([p[y:y+image.shape[0], x:x+image.shape[1]]
                      for y in range(k) for x in range(k)])
    return np.median(stack, axis=0).astype(np.uint8)
def gradients(image, kernel):
    gx = correlate(image, kernel)
    gy = correlate(image, kernel.T)
    return gx, gy
def nms(mag, angle):
    deg = (np.rad2deg(angle) + 180) % 180
    p = np.pad(mag, 1)
    a = p[1:-1, 1:-1]
    pairs = [(p[1:-1, :-2], p[1:-1, 2:]),
             (p[:-2, 2:], p[2:, :-2]),
             (p[:-2, 1:-1], p[2:, 1:-1]),
             (p[:-2, :-2], p[2:, 2:])]
    bands = [(deg < 22.5)|(deg >= 157.5), (deg >= 22.5)&(deg < 67.5),
             (deg >= 67.5)&(deg < 112.5), (deg >= 112.5)&(deg < 157.5)]
    keep = np.zeros(a.shape, bool)
    for band, (lo, hi) in zip(bands, pairs):
        keep |= band & (a >= lo) & (a >= hi)
    return np.where(keep, mag, 0)
def hysteresis(weak, strong):
    weak, strong = weak.astype(bool), strong.astype(bool)
    count, labels = cv2.connectedComponents(weak.astype(np.uint8), connectivity=8)
    if count <= 1:
        return np.zeros(weak.shape, np.uint8)
    good = np.unique(labels[strong])
    good = good[good != 0]
    return np.isin(labels, good).astype(np.uint8)*255
def own_canny(image, low=50, high=150):
    blur = correlate(image, cv2.getGaussianKernel(5, 1.4) @ cv2.getGaussianKernel(5, 1.4).T)
    gx, gy = gradients(blur, np.array([[-1, 0, 1],[-2, 0, 2],[-1, 0, 1]]))
    thin = nms(np.hypot(gx, gy), np.arctan2(gy, gx))
    return hysteresis(thin >= low, thin >= high)
def own_harris(image, block=3, k=.04):
    gx, gy = gradients(image.astype(np.float32), np.array([[-1, 0, 1],[-2, 0, 2],[-1, 0, 1]]) / (4*block))
    box = np.ones((block, block))
    xx, yy, xy = (correlate(v, box) for v in (gx*gx, gy*gy, gx*gy))
    return xx*yy - xy*xy - k*(xx+yy)**2
def own_fast(image, threshold=25, n=9):
    offsets = [(0,-3),(1,-3),(2,-2),(3,-1),(3,0),(3,1),(2,2),(1,3),
               (0,3),(-1,3),(-2,2),(-3,1),(-3,0),(-3,-1),(-2,-2),(-1,-3)]
    f = image.astype(np.int16)
    p = np.pad(f, 3, mode='reflect')
    ring = np.stack([p[3+dy:3+dy+f.shape[0],3+dx:3+dx+f.shape[1]] for dx,dy in offsets])
    bright, dark = ring >= f+threshold, ring <= f-threshold
    found = np.zeros(f.shape, bool)
    for start in range(16):
        ids = [(start+i)%16 for i in range(n)]
        found |= np.all(bright[ids], axis=0) | np.all(dark[ids], axis=0)
    found[:3,:] = found[-3:,:] = False
    found[:,:3] = found[:,-3:] = False
    return found.astype(np.uint8)*255
def compare_opencv(image, out):
    k_s = np.array([[-1,0,1],[-2,0,2],[-1,0,1]], float)
    k_sh = np.array([[-3,0,3],[-10,0,10],[-3,0,3]], float)
    variants = [
        ('equalizeHist', equalize(image), cv2.equalizeHist(image)),
        ('blur', np.clip(np.rint(correlate(image,np.ones((5,5))/25)),0,255).astype(np.uint8),
         cv2.blur(image,(5,5),borderType=cv2.BORDER_REFLECT_101)),
        ('GaussianBlur', np.clip(np.rint(correlate(image,cv2.getGaussianKernel(5,1.2) @ cv2.getGaussianKernel(5,1.2).T)),0,255).astype(np.uint8),
         cv2.GaussianBlur(image,(5,5),1.2,borderType=cv2.BORDER_REFLECT_101)),
        ('medianBlur', median_own(image,5), cv2.medianBlur(image,5)),
        ('Sobel dx', correlate(image,k_s), cv2.Sobel(image,cv2.CV_64F,1,0,ksize=3)),
        ('Scharr dx', correlate(image,k_sh), cv2.Scharr(image,cv2.CV_64F,1,0)),
        ('Laplacian k1', correlate(image,np.array([[0,1,0],[1,-4,1],[0,1,0]])),
         cv2.Laplacian(image,cv2.CV_64F,ksize=1)),
        ('Canny (approx)', own_canny(image),cv2.Canny(image,50,150)),
        ('cornerHarris', own_harris(image),cv2.cornerHarris(np.float32(image),3,3,.04)),
    ]
    fast = cv2.FastFeatureDetector_create(threshold=25, nonmaxSuppression=False,
                                          type=cv2.FAST_FEATURE_DETECTOR_TYPE_9_16)
    ref = np.zeros_like(image)
    for kp in fast.detect(image,None):
        x,y = np.rint(kp.pt).astype(int)
        ref[y,x] = 255
    variants.append(('FAST 9/16',own_fast(image),ref))
    rows = []
    for name, own, library in variants:
        a,b = np.asarray(own,float),np.asarray(library,float)
        mae = np.mean(np.abs(a-b))
        maximum = np.max(np.abs(a-b))
        rows.append((name,mae,maximum,np.mean((a-b)**2)))
        if name in ('cornerHarris','Sobel dx','Scharr dx','Laplacian k1'):
            extent = max(np.max(np.abs(a)),np.max(np.abs(b)),1)
            a,b = (v/extent*127+128 for v in (a,b))
        adv_panel(out/f'01_{name.split()[0]}.png', [('own',a),('OpenCV',b),('abs difference',np.abs(a-b))],3)
    with (out/'01_opencv_comparison.csv').open('w',newline='') as f:
        writer=csv.writer(f); writer.writerow(['method','MAE','max_abs_error','MSE']);writer.writerows(rows)
def transfer(radius, kind, a, b=None):
    if b is not None:
        return transfer(radius,kind,b)-transfer(radius,kind,a)
    if kind=='ideal': return (radius <= a).astype(float)
    if kind=='linear': return np.clip(1-radius/a,0,1)
    if kind=='exponential': return np.exp(-radius/a)
    raise ValueError(kind)
def fourier_experiment(image,out):
    h,w=image.shape
    fy,fx=np.meshgrid(np.fft.fftshift(np.fft.fftfreq(h))*h,
                      np.fft.fftshift(np.fft.fftfreq(w))*w,indexing='ij')
    radius=np.hypot(fx,fy)
    base=max(4,min(h,w)/10)
    spectrum=np.fft.fftshift(np.fft.fft2(image.astype(float)))
    entries=[('Original',image)]
    rows=[]
    for kind in ('ideal','linear','exponential'):
        for band in ('low','high','band'):
            low=transfer(radius,kind,base)
            mask={'low':low,'high':1-low,'band':transfer(radius,kind,base*.6,base*2)}[band]
            reconstructed=np.fft.ifft2(np.fft.ifftshift(spectrum*mask)).real
            display=np.clip(reconstructed+128,0,255) if band=='high' else reconstructed
            adv_save(out/f'02_{kind}_{band}.png',display)
            adv_save(out/f'02_mask_{kind}_{band}.png',mask*255)
            entries.append((f'{kind} {band}',display))
            rows.append((kind,band,round(float(mask.mean()),5),
                         round(float(np.mean((reconstructed-image)**2)),3)))
    adv_panel(out/'02_fourier_comparison.png',entries,4)
    with (out/'02_fourier_metrics.csv').open('w',newline='') as f:
        wr=csv.writer(f);wr.writerow(['profile','band','mean_transfer','MSE_to_original']);wr.writerows(rows)
def confidence_map(image,gx,gy,window=5):
    h,w=image.shape
    p=window//2
    source=image.astype(np.float32)
    padded=cv2.copyMakeBorder(source,p,p,p,p,cv2.BORDER_REFLECT_101)
    patches=np.stack([padded[y:y+h,x:x+w] for y in range(window) for x in range(window)])
    patches=patches-patches.mean(axis=0)
    norm=np.sqrt(np.sum(patches**2,axis=0)) + 1e-9
    theta=np.arctan2(gy,gx)
    yy,xx=np.mgrid[-p:p+1,-p:p+1]
    templates=np.stack([np.where(xx*np.cos(t)+yy*np.sin(t)>=0,1.,-1.)
                        for t in np.linspace(-np.pi,np.pi,36,endpoint=False)])
    templates-=templates.mean(axis=(1,2),keepdims=True)
    templates/=np.linalg.norm(templates,axis=(1,2),keepdims=True)
    idx=np.mod(np.rint((theta+np.pi)*36/(2*np.pi)).astype(int),36)
    coeff=templates.reshape(36,-1)[idx].transpose(2,0,1)
    return np.clip(np.abs(np.sum(patches*coeff,axis=0))/norm,0,1)
def meer_georgescu(image,shape='line'):
    smooth=cv2.GaussianBlur(image,(5,5),1.1)
    gx=cv2.Sobel(smooth,cv2.CV_64F,1,0,ksize=3)
    gy=cv2.Sobel(smooth,cv2.CV_64F,0,1,ksize=3)
    mag=np.hypot(gx,gy)
    confidence=confidence_map(smooth,gx,gy)
    unique,counts=np.unique(mag,return_counts=True)
    percentile=np.interp(mag,unique,np.cumsum(counts)/mag.size)
    if shape=='vertical': score=percentile
    elif shape=='horizontal': score=confidence
    elif shape=='line': score=.55*percentile+.45*confidence
    elif shape=='ellipse': score=np.sqrt((.65*percentile)**2+(.75*confidence)**2)
    else: raise ValueError(shape)
    thin=nms(score,np.arctan2(gy,gx))
    edges=hysteresis((thin>=.55)&(mag>0),(thin>=.72)&(mag>0))
    return edges,percentile,confidence,score
def meer_experiment(image,out):
    canny=cv2.Canny(image,50,150)
    variants=[('Original',image),('Canny 50/150',canny)]
    rows=[]
    for name in ('vertical','horizontal','line','ellipse'):
        edge,rho,conf,score=meer_georgescu(image,name)
        variants.append((f'Meer {name}',edge))
        adv_save(out/f'03_meer_{name}.png',edge)
        rows.append((name,int(np.count_nonzero(edge)),
                     round(float(np.mean((edge>0)&(cv2.dilate(canny,np.ones((3,3),np.uint8))>0))),5)))
        if name=='line':
            adv_save(out/'03_gradient_percentile.png',rho*255)
            adv_save(out/'03_confidence.png',conf*255)
            fig,ax=plt.subplots(figsize=(5,5))
            ax.scatter(rho[::4,::4],conf[::4,::4],s=.2,alpha=.1)
            z=np.linspace(0,1,200)
            for t,label in ((.55,'L'),(.72,'H')):
                ax.plot(z,(t-.55*z)/.45,label=label)
            ax.set(xlim=(0,1),ylim=(0,1),xlabel='Gradient percentile',ylabel='Step confidence')
            ax.legend();fig.tight_layout();fig.savefig(out/'03_L_H_curves.png');plt.close(fig)
    adv_panel(out/'03_meer_vs_canny.png',variants,3)
    with (out/'03_meer_comparison.csv').open('w',newline='') as f:
        wr=csv.writer(f);wr.writerow(['curve','edge_pixels','fraction_near_canny']);wr.writerows(rows)
def log_gabor_bank(shape,nscale=4,norient=6,minwave=3,mult=2.1,sigma_on_f=.55):
    h,w=shape
    fy,fx=np.meshgrid(np.fft.fftfreq(h),np.fft.fftfreq(w),indexing='ij')
    radius=np.hypot(fx,fy)
    theta=np.arctan2(fy,fx)
    radius[0,0]=1
    bank=[]
    for o in range(norient):
        angle=o*np.pi/norient
        diff=np.angle(np.exp(1j*(theta-angle)))
        angular=np.exp(-.5*(diff/(np.pi/norient*.75))**2)
        for s in range(nscale):
            f0=1/(minwave*mult**s)
            radial=np.exp(-(np.log(radius/f0)**2)/(2*np.log(sigma_on_f)**2))
            kernel=radial*angular
            kernel[0,0]=0
            bank.append((o,s,kernel))
    return bank
def kovesi_approx(image,nscale=4,norient=6,minwave=3,mult=2.1):
    spectrum=np.fft.fft2(image.astype(float)/255)
    pcs=[];visual=[];total_amplitude=np.zeros(image.shape,float)
    for o in range(norient):
        responses=[]
        for ori,scale,mask in log_gabor_bank(image.shape,nscale,norient,minwave,mult):
            if ori==o:
                response=np.fft.ifft2(spectrum*mask*2)
                responses.append(response)
                if scale==0: visual.append(mask)
        values=np.stack(responses)
        even=np.real(values).sum(axis=0)
        odd=np.imag(values).sum(axis=0)
        energy=np.hypot(even,odd)
        amplitude=np.abs(values).sum(axis=0)
        total_amplitude += amplitude
        noise=np.percentile(amplitude,10)*.25
        pcs.append(np.maximum(energy-noise,0)/(amplitude+1e-6))
    pcs=np.stack(pcs)
    angles=np.arange(norient)*np.pi/norient
    x=pcs*np.cos(angles)[:,None,None]
    y=pcs*np.sin(angles)[:,None,None]
    aa=(x*x).sum(axis=0);bb=2*(x*y).sum(axis=0);cc=(y*y).sum(axis=0)
    delta=np.hypot(bb,aa-cc)
    maximum=(aa+cc+delta)/(2*norient)
    minimum=(aa+cc-delta)/(2*norient)
    direction=.5*np.arctan2(bb,aa-cc)
    return maximum,minimum,direction,pcs,visual,total_amplitude
def kovesi_experiment(image,out):
    rows=[];items=[('Original',image)]
    for label,scales,orients,wave,mult in [('A',3,4,3,2.0),('B',4,6,3,2.1),('C',5,8,4,1.7)]:
        maximum,minimum,direction,pcs,bank,amplitude=kovesi_approx(image,scales,orients,wave,mult)
        strength=np.sqrt(np.maximum(maximum,0))
        thin=nms(strength,direction)
        valid=amplitude>np.percentile(amplitude,65)
        edge=hysteresis((thin>.22)&valid,(thin>.33)&valid)
        corner_strength=cv2.GaussianBlur(minimum,(3,3),.8)
        corner=(edge>0)&(corner_strength>np.percentile(corner_strength,99))\
               &(corner_strength>=cv2.dilate(corner_strength,np.ones((5,5),np.uint8)))
        line=(edge>0)&~corner
        classes=np.zeros(image.shape,np.uint8);classes[line]=1;classes[corner]=2
        adv_save(out/f'04_{label}_strength.png',strength*255)
        adv_save(out/f'04_{label}_edges.png',edge)
        adv_save(out/f'04_{label}_corners.png',corner.astype(np.uint8)*255)
        adv_save(out/f'04_{label}_classification.png',classes*127)
        items.extend([(f'{label} edges',edge),(f'{label} corners',corner*255)])
        rows.append((label,scales,orients,wave,mult,int(line.sum()),int(corner.sum())))
        fig,axes=plt.subplots(1,min(orients,8),figsize=(min(orients,8)*2,2.4))
        for axis,kernel in zip(np.atleast_1d(axes),bank):
            axis.imshow(np.fft.fftshift(kernel),cmap='magma');axis.axis('off')
        fig.suptitle(f'Log-Gabor transfer masks, set {label}')
        fig.tight_layout();fig.savefig(out/f'04_{label}_gabor_bank.png',dpi=120);plt.close(fig)
    adv_panel(out/'04_kovesi_comparison.png',items,4)
    with (out/'04_feature_classes.csv').open('w',newline='') as f:
        wr=csv.writer(f);wr.writerow(['set','scales','orientations','min_wavelength','multiplier','edge_only','corner']);wr.writerows(rows)
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("image", help="Основне вхідне зображення")
    ap.add_argument("--target", help="Еталон для середнього і дисперсії (пункт 2)")
    ap.add_argument("--output", default="results", help="Каталог результатів")
    ap.add_argument("--seed", type=int, default=42, help="Seed генератора шуму")
    args = ap.parse_args()
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    img = read_gray(args.image)
    target = read_gray(args.target) if args.target else u8(img.astype(float) * 0.65 + 55)
    rng = np.random.default_rng(args.seed)
    save(out / "00_original.png", img)
    eq, _ = histograma(img)
    save(out / "01_equalized.png", eq)
    save_histograms(out / "01_histograms.png", img, eq)
    scaled = scaling(img, target)
    save(out / "02_target.png", target); save(out / "02_scaled.png", scaled)
    montage(out / "02_comparison.png", [("Source", img), ("Target", target), ("Scaled", scaled)])
    custom_kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], float)
    custom = u8(operator(img, custom_kernel))
    save(out / "03_custom_linear_operator.png", custom)
    noisy_g = noise(img, 25, rng)
    noisy_sp = salt_pepper(img, 0.08, rng)
    trials = []
    best = {}
    for noise_name, noisy in (("gaussian", noisy_g), ("salt_pepper", noisy_sp)):
        save(out / f"04_{noise_name}_noisy.png", noisy)
        for method in ("rectangle", "median", "gaussian", "sigma"):
            for ksize in (3, 5, 7):
                sigmas = ((0.8, 1.2, 2.0) if method == "gaussian" else
                          (10.0, 20.0, 30.0, 45.0) if method == "sigma" else (None,))
                for sigma in sigmas:
                    if method == "rectangle":
                        result = rect_filt(noisy, ksize)
                    elif method == "median":
                        result = med_filt(noisy, ksize)
                    elif method == "gaussian":
                        result = gaus_filt(noisy, ksize, sigma)
                    else:
                        result = sigma_filt(noisy, ksize, sigma)
                    error = mse(img, result)
                    trials.append((noise_name, method, ksize, sigma, error, psnr(img, result)))
                    key = (noise_name, method)
                    if key not in best or error < best[key][0]:
                        best[key] = (error, ksize, sigma, result.copy())
    with (out / "04_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["noise", "method", "ksize", "sigma", "MSE", "PSNR_dB"])
        for noise_name, method, ksize, sigma, error, score in trials:
            w.writerow([noise_name, method, ksize, "" if sigma is None else sigma,
                        f"{error:.4f}", f"{score:.4f}"])
    with (out / "04_best_parameters.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["noise", "method", "ksize", "sigma", "MSE", "PSNR_dB", "best_overall"])
        for noise_name, noisy in (("gaussian", noisy_g), ("salt_pepper", noisy_sp)):
            overall = min((best[(noise_name, method)][0], method)
                          for method in ("rectangle", "median", "gaussian", "sigma"))[1]
            items = [("Original", img), ("Noisy", noisy)]
            for method in ("rectangle", "median", "gaussian", "sigma"):
                error, ksize, sigma, result = best[(noise_name, method)]
                label = f"{method} {ksize}x{ksize}" + (f", sigma={sigma:g}" if sigma is not None else "")
                items.append((label, result))
                save(out / f"04_{noise_name}_{method}_best.png", result)
                w.writerow([noise_name, method, ksize, "" if sigma is None else sigma,
                            f"{error:.4f}", f"{psnr(img, result):.4f}", method == overall])
            montage(out / f"04_{noise_name}_filters.png", items)
            save(out / f"04_{noise_name}_best_overall.png", best[(noise_name, overall)][3])
    blurred = gaus_filt(img, 9, 2.2)
    save(out / "05_blurred.png", blurred)
    sharp_trials = []
    best_sharp = {}
    for method in ("gaussian", "median", "rectangle"):
        for ksize in (3, 5, 7):
            sigmas = (0.8, 1.2, 2.0) if method == "gaussian" else (None,)
            for sigma in sigmas:
                for amount in (0.5, 1.0, 1.5, 2.0, 2.5):
                    result = unsharp_mask(blurred, amount, ksize,
                                          sigma if sigma is not None else 1.2, method)
                    error = mse(img, result)
                    sharp_trials.append((method, ksize, sigma, amount, error,
                                         psnr(img, result)))
                    if method not in best_sharp or error < best_sharp[method][0]:
                        best_sharp[method] = (error, ksize, sigma, amount, result.copy())
    with (out / "05_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["method", "ksize", "sigma", "amount", "MSE", "PSNR_dB"])
        for method, ksize, sigma, amount, error, score in sharp_trials:
            w.writerow([method, ksize, "" if sigma is None else sigma,
                        amount, f"{error:.4f}", f"{score:.4f}"])
    best_method = min(best_sharp, key=lambda name: best_sharp[name][0])
    with (out / "05_best_parameters.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["method", "ksize", "sigma", "amount", "MSE", "PSNR_dB", "best_overall"])
        sharp_items = [("Original", img), ("Blurred", blurred)]
        for method in ("gaussian", "median", "rectangle"):
            error, ksize, sigma, amount, result = best_sharp[method]
            label = f"{method} {ksize}x{ksize}, amount={amount:g}"
            if sigma is not None:
                label += f", sigma={sigma:g}"
            sharp_items.append((label, result))
            save(out / f"05_{method}_best.png", result)
            w.writerow([method, ksize, "" if sigma is None else sigma,
                        amount, f"{error:.4f}", f"{psnr(img, result):.4f}",
                        method == best_method])
    montage(out / "05_unsharp_comparison.png", sharp_items, 3)
    save(out / "05_unsharp_best.png", best_sharp[best_method][4])
    compare_edge_detectors(img, out)
    compare_corner_detectors(img, out)
    multi = [("Original", img)]
    for s, t in ((1.0, 5), (1.4, 8), (2.0, 12)):
        multi.append((f"LoG sigma={s}, t={t}", log_edges(img, s, t)))
    for s1, s2, t in ((0.8, 1.28, 4), (1.0, 1.6, 6), (1.4, 2.24, 8)):
        multi.append((f"DoG {s1}/{s2}, t={t}", dog_edges(img, s1, s2, t)))
    montage(out / "08_log_dog_comparison.png", multi, 3)
    extra = out / "additional"
    extra.mkdir(exist_ok=True)
    compare_opencv(img, extra)
    fourier_experiment(img, extra)
    meer_experiment(img, extra)
    kovesi_experiment(img, extra)
    print(f"Result at: {out.resolve()}")
    print(f"Source mean/var: {img.mean():.3f}/{img.var():.3f}")
    print(f"Target mean/var: {target.mean():.3f}/{target.var():.3f}")
    print(f"Scaled mean/var: {scaled.mean():.3f}/{scaled.var():.3f}")
    print(f"Difference from target (mean/var): {scaled.mean() - target.mean():+.3f}/{scaled.var() - target.var():+.3f}")
if __name__ == "__main__":
    main()
