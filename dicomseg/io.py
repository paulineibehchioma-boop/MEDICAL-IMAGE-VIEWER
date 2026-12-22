from pathlib import Path
import numpy as np
import pydicom


def _position(ds):
    """Position of a slice along the scan direction."""
    if "ImagePositionPatient" in ds and "ImageOrientationPatient" in ds:
        o = np.array(ds.ImageOrientationPatient, float)
        return float(np.dot(np.cross(o[:3], o[3:]), np.array(ds.ImagePositionPatient, float)))
    return float(getattr(ds, "InstanceNumber", 0))


def load(path):
    """Load a DICOM file, or a folder holding ONE series.
    Returns (volume[z, y, x], spacing (z, y, x) in mm, default window (center, width))."""
    path = Path(path)
    files = [path] if path.is_file() else sorted(p for p in path.iterdir() if p.is_file())
    slices = []
    for f in files:
        try:
            ds = pydicom.dcmread(f)
        except pydicom.errors.InvalidDicomError:
            continue
        if "PixelData" in ds:
            slices.append(ds)
    if not slices:
        raise ValueError(f"no DICOM images in {path}")
    if len({getattr(s, "SeriesInstanceUID", None) for s in slices}) > 1:
        raise ValueError("folder holds more than one series")
    slices.sort(key=_position)
    frames = []
    for s in slices:
        a = s.pixel_array.astype(np.float32)
        if a.ndim != 2:
            raise ValueError("only single-frame greyscale images are supported")
        a = a * float(getattr(s, "RescaleSlope", 1)) + float(getattr(s, "RescaleIntercept", 0))
        if getattr(s, "PhotometricInterpretation", "") == "MONOCHROME1":
            a = a.max() + a.min() - a
        frames.append(a)
    vol = np.stack(frames)
    first = slices[0]
    dy, dx = (float(v) for v in getattr(first, "PixelSpacing", (1, 1)))
    if len(slices) > 1:
        dz = float(np.median(np.abs(np.diff([_position(s) for s in slices]))))
    else:
        dz = float(getattr(first, "SliceThickness", 1))

    def one(value):
        return float(value[0] if isinstance(value, pydicom.multival.MultiValue) else value)

    if "WindowCenter" in first and "WindowWidth" in first and getattr(first, "PhotometricInterpretation", "") != "MONOCHROME1":
        win = (one(first.WindowCenter), one(first.WindowWidth))
    else:
        lo, hi = np.percentile(vol, [1, 99])
        win = (float(lo + hi) / 2, float(max(hi - lo, 1)))
    return vol, (dz, dy, dx), win
