import argparse
import json
import math
from collections import deque
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def largest_component(mask):
    h, w = mask.shape
    seen = np.zeros_like(mask)
    components = []
    for y, x in zip(*np.nonzero(mask)):
        if seen[y, x]:
            continue
        seen[y, x] = True
        queue = deque([(y, x)])
        pixels = []
        while queue:
            cy, cx = queue.popleft()
            pixels.append((cy, cx))
            for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0)):
                ny, nx = cy + dy, cx + dx
                if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not seen[ny, nx]:
                    seen[ny, nx] = True
                    queue.append((ny, nx))
        components.append(pixels)
    if not components:
        raise ValueError('No foreground pixels: change threshold or --dark.')
    result = np.zeros_like(mask)
    for y, x in max(components, key=len):
        result[y, x] = True
    return result, sorted((len(c) for c in components), reverse=True)


def geometry(mask):
    y, x = np.nonzero(mask)
    cx, cy = float(x.mean()), float(y.mean())
    dx, dy = x - cx, y - cy
    a, b, c = float(np.mean(dx*dx)), float(np.mean(dx*dy)), float(np.mean(dy*dy))
    delta = math.hypot(a-c, 2*b)
    l1, l2 = (a+c+delta)/2, max(0., (a+c-delta)/2)
    isotropic = delta <= 1e-10 * max(1., a+c)
    theta = 0. if isotropic else .5*math.atan2(2*b, a-c)
    return dict(area_px=int(len(x)), centroid_xy=[cx, cy],
                axis_angle_deg=None if isotropic else math.degrees(theta),
                axis_unique=not isotropic, eigenvalues=[l1, l2],
                eccentricity=math.sqrt(max(0., 1-l2/l1)) if l1 else 0.), theta


def voss_contour(mask):
    h, w = mask.shape
    def inside(y, x):
        return 0 <= y < h and 0 <= x < w and bool(mask[y, x])
    dirs = ((1, 0), (0, 1), (-1, 0), (0, -1))
    right = ((0, 0), (0, -1), (-1, -1), (-1, 0))
    left = ((-1, 0), (0, 0), (0, -1), (-1, -1))
    sy, sx = next(zip(*np.nonzero(mask)))
    start = (int(sx), int(sy), 0)
    x, y, d = start
    points = []
    visited = set()
    while True:
        state = (x, y, d)
        if state in visited:
            raise RuntimeError('Contour closed at an unexpected directed edge.')
        visited.add(state)
        points.append((x-.5, y-.5))
        dx, dy = dirs[d]
        x, y = x+dx, y+dy
        for nd in ((d+1)%4, d, (d-1)%4, (d+2)%4):
            ry, rx = right[nd]
            ly, lx = left[nd]
            if inside(y+ry, x+rx) and not inside(y+ly, x+lx):
                d = nd
                break
        else:
            raise RuntimeError('No next boundary edge.')
        if (x, y, d) == start:
            break
    return np.asarray(points, float)


def curvature(points, sigma, step):
    n = len(points)
    step = max(1, min(step, max(1, (n-1)//3)))
    radius = max(1, math.ceil(3*sigma))
    offsets = np.arange(-radius, radius+1)
    weights = np.exp(-offsets**2/(2*sigma*sigma))
    weights /= weights.sum()
    smooth = sum(w*np.roll(points, int(k), axis=0) for k, w in zip(offsets, weights))
    before, after = np.roll(smooth, step, axis=0), np.roll(smooth, -step, axis=0)
    first = (after-before)/(2*step)
    second = (after-2*smooth+before)/(step*step)
    speed = np.sum(first*first, axis=1)**1.5
    valid = speed > 1e-12
    kappa = np.full(n, np.nan)
    kappa[valid] = np.abs(first[valid, 0]*second[valid, 1]-first[valid, 1]*second[valid, 0])/speed[valid]
    return kappa, smooth


def edt_1d(f):
    sites = np.flatnonzero(np.isfinite(f))
    if not len(sites):
        return np.full(len(f), np.inf)
    v = np.empty(len(sites), int)
    z = np.empty(len(sites)+1, float)
    k = 0
    v[0], z[0], z[1] = sites[0], -np.inf, np.inf
    for q in sites[1:]:
        s = ((f[q]+q*q)-(f[v[k]]+v[k]*v[k]))/(2*(q-v[k]))
        while s <= z[k]:
            k -= 1
            s = ((f[q]+q*q)-(f[v[k]]+v[k]*v[k]))/(2*(q-v[k]))
        k += 1
        v[k], z[k], z[k+1] = q, s, np.inf
    out = np.empty(len(f))
    k = 0
    for q in range(len(f)):
        while z[k+1] < q:
            k += 1
        out[q] = (q-v[k])**2+f[v[k]]
    return out


def sedt(mask):
    padded = np.pad(mask, 1)
    f = np.where(padded, np.inf, 0.)
    intermediate = np.array([edt_1d(row) for row in f])
    result = np.array([edt_1d(col) for col in intermediate.T]).T
    return intermediate[1:-1, 1:-1], result[1:-1, 1:-1]


def sobel_edges(gray, threshold):
    p = np.pad(gray.astype(float), 1, mode='edge')
    kx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
    gx, gy = np.zeros_like(gray, float), np.zeros_like(gray, float)
    for y in range(3):
        for x in range(3):
            block = p[y:y+gray.shape[0], x:x+gray.shape[1]]
            gx += kx[y, x]*block
            gy += kx.T[y, x]*block
    return np.hypot(gx, gy) >= threshold


def hough_lines(edges, min_votes, max_lines):
    h, w = edges.shape
    radius = math.ceil(math.hypot(h, w))
    theta = np.deg2rad(np.arange(180))
    acc = np.zeros((2*radius+1, 180), np.int32)
    cols = np.arange(180)
    for y, x in zip(*np.nonzero(edges)):
        rows = np.rint(x*np.cos(theta)+y*np.sin(theta)).astype(int)+radius
        acc[rows, cols] += 1
    work = acc.copy()
    lines = []
    for _ in range(max_lines):
        r, t = np.unravel_index(np.argmax(work), work.shape)
        votes = int(work[r, t])
        if votes < min_votes or votes == 0:
            break
        lines.append((int(r-radius), float(theta[t]), votes))
        for dt in range(-5, 6):
            raw = t+dt
            tt = raw % 180
            rr = 2*radius-r if raw < 0 or raw >= 180 else r
            work[max(0, rr-8):min(len(work), rr+9), tt] = 0
    return acc, lines


def heatmap(data, path, title):
    plt.figure(figsize=(7, 5))
    plt.imshow(data, cmap='inferno')
    plt.colorbar()
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def analyze(args):
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    gray = np.array(Image.open(args.input).convert('L'))
    mask, sizes = largest_component(gray < args.threshold if args.dark else gray >= args.threshold)
    Image.fromarray(mask.astype('uint8')*255).save(out/'01_mask.png')
    stats, theta = geometry(mask)
    contour = voss_contour(mask)
    stats['outer_perimeter_cell_edges_px'] = float(np.linalg.norm(np.roll(contour, -1, axis=0)-contour, axis=1).sum())
    kappa, smooth = curvature(contour, args.sigma, args.step)
    stats['component_sizes_px'] = sizes
    stats['curvature_sigma'] = args.sigma
    stats['curvature_step'] = args.step
    if np.any(np.isfinite(kappa)):
        imin, imax = int(np.nanargmin(kappa)), int(np.nanargmax(kappa))
        stats['absolute_curvature_1_per_px'] = dict(min=float(kappa[imin]), max=float(kappa[imax]), mean=float(np.nanmean(kappa)))
        stats['curvature_extrema_contour_xy'] = dict(min=contour[imin].tolist(), max=contour[imax].tolist())
    else:
        imin = imax = 0
        stats['absolute_curvature_1_per_px'] = None
    plt.figure(figsize=(8, 6))
    plt.imshow(mask, cmap='gray', vmin=0, vmax=1)
    cx, cy = stats['centroid_xy']
    length = math.hypot(*mask.shape)
    plt.plot([cx-length*math.cos(theta), cx+length*math.cos(theta)], [cy-length*math.sin(theta), cy+length*math.sin(theta)], 'c-', label='Principal axis' if stats['axis_unique'] else 'Arbitrary axis (isotropic)')
    plt.scatter([cx], [cy], c='red', marker='+', s=140, label='Centroid')
    closed = np.vstack([contour, contour[0]])
    plt.plot(closed[:, 0], closed[:, 1], color='lime', linewidth=1, label='Voss outer contour')
    plt.xlim(-2, mask.shape[1]+1)
    plt.ylim(mask.shape[0]+1, -2)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out/'02_geometry_contour.png', dpi=150)
    plt.close()
    plt.figure(figsize=(8, 6))
    plt.imshow(mask, cmap='gray')
    sc = plt.scatter(contour[:, 0], contour[:, 1], c=kappa, cmap='turbo', s=8)
    plt.colorbar(sc, label='Absolute curvature [1/pixel]')
    for i, color, label in ((imin, 'lime', 'Minimum'), (imax, 'red', 'Maximum')):
        plt.scatter(*contour[i], c=color, edgecolors='black', s=80, label=label)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out/'03_curvature.png', dpi=150)
    plt.close()
    first, squared = sedt(mask)
    np.save(out/'distance_squared.npy', squared)
    np.save(out/'distance.npy', np.sqrt(squared))
    heatmap(first, out/'04_distance_horizontal.png', 'Horizontal squared distance')
    heatmap(np.sqrt(squared), out/'05_distance.png', 'Euclidean distance to background pixel center')
    heatmap(squared, out/'06_distance_squared.png', 'Squared Euclidean distance')
    np.savetxt(out/'contour_curvature.csv', np.column_stack((contour, smooth, kappa)), delimiter=',', header='x,y,smooth_x,smooth_y,absolute_curvature', comments='')
    if args.lines:
        source = Image.open(args.lines).convert('RGB')
        edges = sobel_edges(np.array(source.convert('L')), args.edge_threshold)
        Image.fromarray(edges.astype('uint8')*255).save(out/'07_edges.png')
        acc, lines = hough_lines(edges, args.votes, args.max_lines)
        heatmap(acc, out/'08_hough_accumulator.png', 'Hough accumulator: theta column, rho row')
        draw = ImageDraw.Draw(source)
        extent = 2*math.hypot(*edges.shape)
        for rho, angle, votes in lines:
            c, s = math.cos(angle), math.sin(angle)
            x, y = rho*c, rho*s
            draw.line([(x-extent*s, y+extent*c), (x+extent*s, y-extent*c)], fill='red', width=2)
        source.save(out/'09_hough_lines.png')
        stats['hough_lines'] = [dict(rho_px=r, theta_deg=math.degrees(t), votes=v) for r, t, v in lines]
    (out/'results.json').write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    if args.show:
        for name in ('02_geometry_contour.png', '03_curvature.png', '05_distance.png', '09_hough_lines.png'):
            if (out/name).exists():
                Image.open(out/name).show()



def main():
    p = argparse.ArgumentParser(description='Own implementations: region, Voss contour, curvature, SEDT, Hough lines')
    p.add_argument('--input')
    p.add_argument('--lines', help='Separate image for Hough lines')
    p.add_argument('--output', default='results')
    p.add_argument('--show', action='store_true', help='Open saved result images in system viewer')
    p.add_argument('--threshold', type=int, default=128)
    p.add_argument('--dark', action='store_true', help='Foreground is darker than threshold')
    p.add_argument('--sigma', type=float, default=3., help='Contour smoothing sigma in pixels')
    p.add_argument('--step', type=int, default=5, help='Finite-difference step along contour')
    p.add_argument('--edge-threshold', type=float, default=100.)
    p.add_argument('--votes', type=int, default=100)
    p.add_argument('--max-lines', type=int, default=12)
    args = p.parse_args()
    if not 0 <= args.threshold <= 255 or args.sigma <= 0 or args.step < 1 or args.votes < 1 or args.edge_threshold <= 0 or args.max_lines < 1:
        p.error('Invalid parameters: threshold 0..255; sigma, step, votes, edge-threshold, max-lines > 0.')
    if not args.input:
        p.error('Specify an image')
    try:
        analyze(args)
    except (ValueError, OSError, RuntimeError) as exc:
        p.exit(1, f'Error: {exc}\n')


if __name__ == '__main__':
    main()
