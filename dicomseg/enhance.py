"""2D image enhancement written in NumPy. Display images are in [0, 1]."""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def window(img, center, width):
    return np.clip((img - (center - width / 2)) / max(width, 1e-6), 0, 1)


def gamma(img, g=0.7):
    return np.clip(img, 0, 1) ** g


def equalise(img, bins=256):
    hist, edges = np.histogram(img, bins=bins, range=(0, 1))
    cdf = hist.cumsum().astype(float)
    low = cdf[cdf > 0][0]
    if cdf[-1] == low:
        return img.copy()
    return np.interp(img, edges[:-1], np.clip((cdf - low) / (cdf[-1] - low), 0, 1))


def gaussian(img, sigma=1.0):
    r = max(int(3 * sigma), 1)
    k = np.exp(-np.arange(-r, r + 1) ** 2 / (2 * sigma ** 2))
    k /= k.sum()
    out = np.pad(img, r, mode="edge")
    for axis in (0, 1):
        out = sliding_window_view(out, len(k), axis=axis) @ k
    return out


def median(img, size=3):
    padded = np.pad(img, size // 2, mode="edge")
    return np.median(sliding_window_view(padded, (size, size)), axis=(-2, -1))


def unsharp(img, amount=1.0, sigma=1.5):
    return np.clip(img + amount * (img - gaussian(img, sigma)), 0, 1)


FILTERS = {"none": lambda a: a, "gamma": gamma, "equalise": equalise,
           "gaussian": gaussian, "median": median, "sharpen": unsharp}
