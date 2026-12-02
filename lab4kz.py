import argparse
import csv
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
def grad(z):
    q, p = np.gradient(z)
    return p, q
def two(p, q):
    a = np.zeros_like(p)
    b = a.copy()
    a[0, 1:] = np.cumsum((p[0, 1:] + p[0, :-1]) / 2)
    a[1:] = a[0] + np.cumsum((q[1:] + q[:-1]) / 2, axis=0)
    b[1:, 0] = np.cumsum((q[1:, 0] + q[:-1, 0]) / 2)
    b[:, 1:] = b[:, 0, None] + np.cumsum((p[:, 1:] + p[:, :-1]) / 2, axis=1)
    return (a + b) / 2
def spectral(p, q, l=(0, 0, 0)):
    h, w = p.shape
    x, y = np.meshgrid(2 * np.pi * np.fft.fftfreq(w),
                       2 * np.pi * np.fft.fftfreq(h))
    s = x * x + y * y
    a, b, c = l
    den = a + (1 + b) * s + c * s * s
    den[0, 0] = 1
    f = -1j * (x * np.fft.fft2(p) + y * np.fft.fft2(q)) / den
    f[0, 0] = 0
    return np.fft.ifft2(f).real
def align(a, z):
    return a - a.mean() + z.mean()
def rmse(a, z):
    return np.sqrt(np.mean((a - z) ** 2))
def load(path, kind):
    if str(path).endswith('.npy'):
        a = np.load(path)
    else:
        img = Image.open(path).convert('L')
        a = np.asarray(img) / 255
        a = 2 + a
    a = np.asarray(a, dtype=float)
    h, w = a.shape
    y, x = np.indices(a.shape)
    factor = np.sqrt(1 + ((x - (w - 1) / 2) / 120) ** 2
                       + ((y - (h - 1) / 2) / 120) ** 2)

    if kind == 'distance':
        return a / factor
    elif kind == 'height':
        return 5 - a
    else:
        return a
def run(out, source=None, kind='depth', show=False):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    n = 128
    y, x = np.indices((n, n))
    k = 2 * np.pi / n
    z1 = 3 + 0.4 * np.cos(k * x) * np.cos(k * y)
    p1 = -0.4 * k * np.sin(k * x) * np.cos(k * y)
    q1 = -0.4 * k * np.cos(k * x) * np.sin(k * y)
    z2 = 3 + 0.25 * np.sin(2 * k * x) + 0.35 * np.cos(k * y)
    p2 = 0.5 * k * np.cos(2 * k * x)
    q2 = -0.35 * k * np.sin(k * y)
    z3 = 3 + 0.5 * (x > 64) + 0.2 * np.abs(y - 64) / 64
    surfaces = [
        ('wave', z1, (p1, q1)),
        ('mixed', z2, (p2, q2)),
        ('step', z3, None)
    ]
    img = np.uint8(np.clip((z1 - 2) * 255, 0, 255))
    Image.fromarray(img).save(out / 'input.png')
    if source:
        loaded = load(source, kind)
    else:
        loaded = load(out / 'input.png', 'depth')
    surfaces.append(('loaded', loaded, None))
    rng = np.random.default_rng(42)
    rows = []
    trials = []
    methods = ['Original', 'Two-pass', 'FC', 'WK']
    candidates = []
    for a in [0, 1e-6, 1e-4]:
        for b in [0, 0.01, 0.1]:
            for c in [0, 0.01, 0.1, 1]:
                candidates.append((a, b, c))
    for name, z, g in surfaces:
        if g is not None:
            p, q = g
        else:
            p, q = grad(z)
        h, w = z.shape
        yy, xx = np.indices(z.shape)
        u = (xx - (w - 1) / 2) / 120
        v = (yy - (h - 1) / 2) / 120
        r = z * np.sqrt(1 + u ** 2 + v ** 2)
        pxx, pxy = grad(p)
        qyx, qyy = grad(q)
        xy = (pxy + qyx) / 2
        H = ((1 + q * q) * pxx - 2 * p * q * xy + (1 + p * p) * qyy)
        H = H / (2 * (1 + p * p + q * q) ** 1.5)
        K = (pxx * qyy - xy * xy) / (1 + p * p + q * q) ** 2
        P = np.stack((u * z, v * z, z), axis=-1)
        Pu = np.gradient(P, axis=1)
        Pv = np.gradient(P, axis=0)
        N = np.cross(Pu, Pv)
        norm = np.linalg.norm(N, axis=-1, keepdims=True)
        N /= np.maximum(norm, 1e-12)
        def dot(a, b):
            return np.sum(a * b, axis=-1)
        E = dot(Pu, Pu)
        F = dot(Pu, Pv)
        G = dot(Pv, Pv)
        L = dot(np.gradient(Pu, axis=1), N)
        M = dot(np.gradient(Pu, axis=0), N)
        J = dot(np.gradient(Pv, axis=0), N)
        d = np.maximum(E * G - F * F, 1e-20)
        H = (E * J - 2 * F * M + G * L) / (2 * d)
        K = (L * J - M * M) / d
        np.savez(out / f'{name}_maps.npz', depth=z, distance=r,
                 height=5 - z, p=p, q=q, H=H, K=K)
        fig, axs = plt.subplots(2, 4, figsize=(12, 6))
        maps = [z, r, 5 - z, p, q, H, K, z]
        titles = ['Depth', 'Distance', 'Height', 'p', 'q',
                  'Mean curvature', 'Gaussian curvature', 'Depth (gray)']
        for ax, a, t in zip(axs.flat, maps, titles):
            if t.endswith('gray)'):
                cmap = 'gray'
            else:
                cmap = 'viridis'
            im = ax.imshow(a, cmap=cmap)
            ax.set_title(t)
            fig.colorbar(im, ax=ax, shrink=0.7)
            ax.axis('off')
        fig.tight_layout()
        fig.savefig(out / f'{name}_maps.png', dpi=130)
        plt.close(fig)
        for sigma in [0, 0.01, 0.03]:
            pp = p + rng.normal(0, sigma, p.shape)
            qq = q + rng.normal(0, sigma, q.shape)
            scores = []
            for l in candidates:
                v = align(spectral(pp, qq, l), z)
                e = rmse(v, z)
                scores.append((e, l))
                trials.append([name, sigma, *l, e])
            _, best = min(scores)
            z_two = align(two(pp, qq), z)
            z_fc = align(spectral(pp, qq), z)
            z_wk = align(spectral(pp, qq, best), z)
            results = [z, z_two, z_fc, z_wk]
            fig, axs = plt.subplots(2, 4, figsize=(12, 6))
            lo, hi = z.min(), z.max()
            for i, (a, t) in enumerate(zip(results, methods)):
                im = axs[0, i].imshow(a, vmin=lo, vmax=hi)
                axs[0, i].set_title(t)
                fig.colorbar(im, ax=axs[0, i], shrink=0.7)
                im = axs[1, i].imshow(a - z, cmap='coolwarm')
                fig.colorbar(im, ax=axs[1, i], shrink=0.7)
                error = rmse(a, z)
                axs[1, i].set_title(f'RMSE {error:.5f}')
                if i != 0:
                    rows.append([name, sigma, t, 0, 0, 0, error])
            for ax in axs.flat:
                ax.axis('off')
            rows[-1][3:6] = best
            fig.tight_layout()
            fig.savefig(out / f'{name}_{sigma}_compare.png', dpi=120)
            plt.close(fig)
            fig = plt.figure(figsize=(12, 4))
            z_min = min(v.min() for v in results)
            z_max = max(v.max() for v in results)
            for i, (a, t) in enumerate(zip(results, methods)):
                ax = fig.add_subplot(1, 4, i + 1, projection='3d')
                ax.plot_surface(xx, yy, a, cmap='viridis', rstride=4, cstride=4)
                ax.set_title(t)
                ax.set_zlim(z_min, z_max)
            fig.tight_layout()
            fig.savefig(out / f'{name}_{sigma}_3d.png', dpi=120)
            plt.close(fig)
            np.savez(out / f'{name}_{sigma}_recon.npz',
                     p=pp, q=qq, two=z_two, fc=z_fc, wk=z_wk)
    metrics_header = ['surface', 'sigma', 'method', 'lambda0',
                      'lambda1', 'lambda2', 'RMSE']
    sweep_header = ['surface', 'sigma', 'lambda0',
                    'lambda1', 'lambda2', 'RMSE']
    csv_files = [
        ('metrics.csv', metrics_header, rows),
        ('sweep.csv', sweep_header, trials)]
    for filename, header, data in csv_files:
        with open(out / filename, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(header)
            writer.writerows(data)
    if show:
        plt.imshow(plt.imread(out / 'wave_0.01_compare.png'))
        plt.axis('off')
        plt.show()
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', default='results')
    parser.add_argument('--input')
    parser.add_argument('--kind', choices=['depth', 'distance', 'height'], default='depth')
    parser.add_argument('--show', action='store_true')
    args = parser.parse_args()
    run(args.out, args.input, args.kind, args.show)
