# DICOM viewer and segmentation

Open a DICOM image or series, adjust the window, enhance it and segment structures. The filters and segmentation methods are written in NumPy; pydicom reads the files and Matplotlib draws the interface.

```bash
pip install -r requirements.txt
python make_demo.py                       # synthetic CT, no patient data
python -m dicomseg.viewer demo_series
python -m pytest
```

- Sliders: slice, window center and width, region-growing tolerance.
- Click on the image to grow a 3D region from that point.
- **Otsu** replaces the current slice's mask with the largest bright region. **Save mask** writes `mask.npy`.

Limits: greyscale single-frame images only; region growing is slow on large volumes and can leak into neighbouring tissue; tested on synthetic data only. Not a medical device. Never commit patient files.

Built with help from an AI assistant (Claude). MIT licence.
