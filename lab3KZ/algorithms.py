from collections import deque
import numpy as np


def grayscale(rgb):
    return np.rint(rgb @ np.array([.299, .587, .114])).astype(np.uint8)


def threshold(gray, t):
    return (gray > t).astype(np.uint8) * 255


def otsu(gray):
    hist = np.bincount(gray.ravel(), minlength=256).astype(float)
    total = hist.sum()
    weight, moment, best, answer = 0., 0., -1., 0
    overall = np.dot(np.arange(256), hist)
    for t in range(256):
        weight += hist[t]
        moment += t * hist[t]
        other = total - weight
        if weight == 0 or other == 0:
            continue
        score = weight * other * (moment / weight - (overall-moment)/other)**2
        if score > best:  
            best, answer = score, t
    return answer


def convolve(image, kernel):
    ry, rx = np.array(kernel.shape)//2
    padded = np.pad(image.astype(float), ((ry, ry), (rx, rx)), mode='reflect')
    out = np.zeros(image.shape, float)
    flipped = kernel[::-1, ::-1]
    for y in range(kernel.shape[0]):
        for x in range(kernel.shape[1]):
            out += flipped[y, x] * padded[y:y+image.shape[0], x:x+image.shape[1]]
    return out


def gaussian(image, sigma):
    if sigma <= 0:
        raise ValueError('sigma must be positive')
    r = max(1, int(np.ceil(3*sigma)))
    x = np.arange(-r, r+1)
    g = np.exp(-x*x/(2*sigma*sigma)); g /= g.sum()
    return convolve(convolve(image, g[None, :]), g[:, None])


def winnemoller(gray, sigma=1., k=1.6, tau=.98, epsilon=0., phi=20.):
    if k <= 1 or phi <= 0 or not 0 < tau <= 1:
        raise ValueError('Require k>1, phi>0, 0<tau<=1')
    src = gray.astype(float)/255
    dog = gaussian(src, sigma) - tau*gaussian(src, k*sigma)
    stylized = np.where(dog >= epsilon, 1., 1.+np.tanh(phi*(dog-epsilon)))
    return np.rint(255*stylized).astype(np.uint8), dog


def grow(classes, connectivity=4):
    h, w = classes.shape
    labels = np.full((h,w), -1, np.int32)
    offsets = [(-1,0),(1,0),(0,-1),(0,1)]
    if connectivity == 8:
        offsets += [(-1,-1),(-1,1),(1,-1),(1,1)]
    count = 0
    for y in range(h):
        for x in range(w):
            if labels[y,x] >= 0:
                continue
            labels[y,x] = count
            queue = deque([(y,x)])
            while queue:
                a,b = queue.popleft()
                for dy,dx in offsets:
                    ny,nx = a+dy,b+dx
                    if 0<=ny<h and 0<=nx<w and labels[ny,nx]<0 and classes[ny,nx]==classes[a,b]:
                        labels[ny,nx] = count
                        queue.append((ny,nx))
            count += 1
    return labels


def mean_shift(rgb, bins=16, bandwidth=32., merge=16., max_iter=40, tol=.1,
               profile="cube"):
    if not 2 <= bins <= 64 or bandwidth <= 0 or merge < 0:
        raise ValueError('Require bins in 2..64, bandwidth>0, merge>=0')
    if profile not in ("cube", "ball", "epanechnikov"):
        raise ValueError("Unknown mean shift profile")
    dimensions = rgb.shape[-1]
    pixels = rgb.reshape(-1, dimensions).astype(float)
    quantized = np.minimum((pixels*bins/256).astype(int), bins-1)
    keys = np.ravel_multi_index(quantized.T, (bins,)*dimensions)
    occupied, inverse, weights = np.unique(keys, return_inverse=True, return_counts=True)
    points = np.zeros((len(occupied), dimensions))
    for c in range(dimensions):
        points[:,c] = np.bincount(inverse, weights=pixels[:,c])/weights
    modes = points.copy()
    iterations = 0
    for iteration in range(max_iter):
        updated = modes.copy()
        for i, center in enumerate(modes):
            difference = points-center
            if profile == "cube":
                distance = np.max(np.abs(difference), axis=1)
            else:
                distance = np.linalg.norm(difference, axis=1)
            inside = distance <= bandwidth
            local_weights = weights[inside]
            if profile == "epanechnikov":
                local_weights = local_weights * (1 - (distance[inside]/bandwidth)**2)
            if local_weights.sum() > 0:
                updated[i] = np.average(points[inside], axis=0, weights=local_weights)
        delta = float(np.max(np.linalg.norm(updated-modes, axis=1)))
        modes = updated; iterations = iteration+1
        if delta < tol:
            break
    parent = np.arange(len(modes))
    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i
    for i in range(len(modes)):
        for j in np.flatnonzero(np.linalg.norm(modes[:i]-modes[i], axis=1)<=merge):
            parent[root(i)] = root(j)
    _, groups = np.unique([root(i) for i in range(len(modes))], return_inverse=True)
    classes = groups[inverse].reshape(rgb.shape[:2])
    return classes, {'occupied_bins':len(points), 'iterations':iterations,
                     'feature_classes':int(groups.max()+1), 'last_shift':delta}


DIRECTIONS = [(-1,0),(1,0),(0,-1),(0,1)]
OPPOSITE = [1,0,3,2]


def data_cost(gray, levels, unary="squared"):
    difference = np.abs(gray[..., None].astype(float) - np.asarray(levels))/255
    if unary == "squared":
        return difference**2
    if unary == "absolute":
        return difference
    raise ValueError("Unknown unary cost")


def potts_edges(gray, smooth, contrast=None):
    gray = gray.astype(float)
    vertical = np.full((gray.shape[0]-1, gray.shape[1]), smooth, float)
    horizontal = np.full((gray.shape[0], gray.shape[1]-1), smooth, float)
    if contrast is not None:
        vertical *= np.exp(-np.abs(gray[1:]-gray[:-1])/contrast)
        horizontal *= np.exp(-np.abs(gray[:,1:]-gray[:,:-1])/contrast)
    return vertical, horizontal


def energy(labels, data, smooth, edges=None):
    value = np.take_along_axis(data, labels[..., None], axis=2).sum()
    vertical, horizontal = (smooth, smooth) if edges is None else edges
    value += (vertical * (labels[1:] != labels[:-1])).sum()
    value += (horizontal * (labels[:,1:] != labels[:,:-1])).sum()
    return float(value)


def belief_propagation(gray, levels=(32.,96.,160.,224.), smooth=.15,
                       max_iter=30, tol=1e-4, damping=.5, *,
                       schedule="sync", unary="squared", contrast=None):
    if (smooth < 0 or not 0 <= damping < 1 or len(levels) < 2 or max_iter < 1
            or tol < 0 or (contrast is not None and contrast <= 0)
            or schedule not in ("sync", "red_black")):
        raise ValueError("Invalid BP parameters")
    h, w = gray.shape
    size, classes = h*w, len(levels)
    data = data_cost(gray, levels, unary)
    unary_flat = data.reshape(size, classes)
    edges = potts_edges(gray, smooth, contrast)
    vertical, horizontal = edges
    grid = np.arange(size).reshape(h,w)
    neighbors = np.full((h,w,4), size, dtype=int)
    neighbors[1:,:,0] = grid[:-1]
    neighbors[:-1,:,1] = grid[1:]
    neighbors[:,1:,2] = grid[:,:-1]
    neighbors[:,:-1,3] = grid[:,1:]
    penalties = np.zeros((h,w,4), float)
    penalties[1:,:,0] = penalties[:-1,:,1] = vertical
    penalties[:,1:,2] = penalties[:,:-1,3] = horizontal
    neighbors = neighbors.reshape(size,4)
    penalties = penalties.reshape(size,4,1)
    messages = np.zeros((size+1,4,classes), float)
    opposite = np.asarray(OPPOSITE)
    all_pixels = np.arange(size)
    if schedule == "sync":
        groups = (all_pixels,)
    else:
        parity = (grid//w + grid%w) % 2
        groups = (grid[parity == 0], grid[parity == 1])
    history = []
    for step in range(max_iter):
        residual = 0.
        for pixels in groups:
            if not pixels.size:
                continue
            incoming = messages[neighbors[pixels], opposite]
            cavity = unary_flat[pixels,None,:] + incoming.sum(axis=1,keepdims=True) - incoming
            update = np.minimum(cavity, cavity.min(axis=2,keepdims=True)+penalties[pixels])
            update -= update.min(axis=2,keepdims=True)
            update[neighbors[pixels] == size] = 0
            previous = messages[pixels]
            update = damping*previous + (1-damping)*update
            residual = max(residual, float(np.max(np.abs(update-previous))))
            messages[pixels] = update
        history.append({"iteration":step+1, "residual":residual})
        if residual < tol:
            break
    beliefs = unary_flat + messages[neighbors, opposite].sum(axis=1)
    labels = beliefs.argmin(axis=1).reshape(h,w).astype(np.int32)
    return labels, {"iterations":len(history), "converged":residual<tol,
                    "energy":energy(labels,data,smooth,edges), "history":history}


def colorize(labels):
    palette = np.random.default_rng(42).integers(35,256,(int(labels.max())+1,3),dtype=np.uint8)
    return palette[labels]
