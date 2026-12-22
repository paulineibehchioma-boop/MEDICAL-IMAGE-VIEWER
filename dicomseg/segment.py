"""Classical segmentation written in NumPy, for 2D images or 3D volumes."""
from collections import deque
import numpy as np


def otsu(img, bins=256):
    """Threshold that maximises the variance between the two classes."""
    hist, edges = np.histogram(img, bins=bins)
    p = hist / hist.sum()
    centres = (edges[:-1] + edges[1:]) / 2
    w = p.cumsum()
    mu = (p * centres).cumsum()
    between = (mu[-1] * w - mu) ** 2 / np.maximum(w * (1 - w), 1e-12)
    between[(w <= 0) | (w >= 1 - 1e-12)] = 0
    return float(edges[np.argmax(between) + 1])


def _neighbours(point, shape):
    for axis in range(len(shape)):
        for step in (-1, 1):
            v = point[axis] + step
            if 0 <= v < shape[axis]:
                yield point[:axis] + (v,) + point[axis + 1:]


def _flood(allowed, seed):
    out = np.zeros(allowed.shape, bool)
    if not allowed[seed]:
        return out
    out[seed] = True
    queue = deque([seed])
    while queue:
        for n in _neighbours(queue.popleft(), allowed.shape):
            if allowed[n] and not out[n]:
                out[n] = True
                queue.append(n)
    return out


def region_grow(img, seed, tolerance):
    """Connected voxels within +/- tolerance of the seed intensity."""
    seed = tuple(int(v) for v in seed)
    return _flood(np.abs(img - img[seed]) <= tolerance, seed)


def largest_component(mask):
    left, best = mask.copy(), np.zeros(mask.shape, bool)
    while left.sum() > best.sum():
        part = _flood(left, tuple(np.argwhere(left)[0]))
        left &= ~part
        if part.sum() > best.sum():
            best = part
    return best


def _morph(mask, grow):
    m = mask if grow else ~mask
    pad = np.pad(m, 1)
    out = pad.copy()
    for axis in range(m.ndim):
        for step in (-1, 1):
            out |= np.roll(pad, step, axis)
    out = out[(slice(1, -1),) * m.ndim]
    return out if grow else ~out


def opening(mask):
    """Erosion then dilation: removes specks and thin bridges."""
    return _morph(_morph(mask, False), True)


def dice(a, b):
    total = a.sum() + b.sum()
    return 1.0 if total == 0 else float(2 * (a & b).sum() / total)


def size_mm(mask, spacing):
    """Area (mm^2) of a 2D mask or volume (mm^3) of a 3D mask."""
    return float(mask.sum() * np.prod(spacing[-mask.ndim:]))
