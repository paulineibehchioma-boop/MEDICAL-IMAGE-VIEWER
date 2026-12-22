"""Write a synthetic CT series (no patient data) to a folder."""
import sys
from pathlib import Path
import numpy as np
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid


def make(folder="demo_series", n=12, size=96):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    z, y, x = np.mgrid[0:n, 0:size, 0:size]
    body = (y - size / 2) ** 2 + (x - size / 2) ** 2 < (0.42 * size) ** 2
    lesion = ((z - n / 2) * 3) ** 2 + (y - size * 0.4) ** 2 + (x - size * 0.6) ** 2 < (size / 8) ** 2
    hu = np.where(body, 40, -1000)
    hu[lesion] = 200
    hu = hu + rng.normal(0, 8, hu.shape)
    series = generate_uid()
    for k in range(n):
        ds = Dataset()
        ds.file_meta = FileMetaDataset()
        ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
        ds.file_meta.MediaStorageSOPClassUID = ds.SOPClassUID = CTImageStorage
        ds.file_meta.MediaStorageSOPInstanceUID = ds.SOPInstanceUID = generate_uid()
        ds.SeriesInstanceUID, ds.Modality, ds.InstanceNumber = series, "CT", k + 1
        ds.ImagePositionPatient, ds.ImageOrientationPatient = [0, 0, 3.0 * k], [1, 0, 0, 0, 1, 0]
        ds.PixelSpacing, ds.SliceThickness = [0.8, 0.8], 3.0
        ds.Rows = ds.Columns = size
        ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
        ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 0
        ds.RescaleSlope, ds.RescaleIntercept = 1, -1024
        ds.WindowCenter, ds.WindowWidth = 40, 400
        ds.PixelData = np.clip(hu[k] + 1024, 0, 65535).astype(np.uint16).tobytes()
        # reversed file names check that slices are sorted by position
        ds.save_as(folder / f"img{n - k:03d}.dcm", enforce_file_format=True)
    return lesion


if __name__ == "__main__":
    make(*sys.argv[1:2])
    print("demo series written")
