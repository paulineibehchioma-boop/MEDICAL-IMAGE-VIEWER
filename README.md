# Medical Image Viewer

Open a DICOM image or series, adjust the window, enhance it and segment structures. The filters and segmentation methods are written in NumPy; pydicom reads the files and Matplotlib draws the interface.

## What is segmentation?

Segmentation means marking out one part of an image, such as an organ or an abnormal spot, so the computer knows which pixels belong to it. Here the marked area is coloured red, and its size is shown in millilitres.

This project offers two simple ways to do it:

- **Click to grow (region growing):** you click on a spot, and the program collects the connected pixels with a similar brightness, including those on neighbouring slices.
- **Otsu:** the program picks a brightness level that separates darker from brighter areas, then keeps the largest bright region on the current slice.

These methods only look at brightness. They do not know what an organ or a tumour is, so a person must check the result.

## Run it

```bash
pip install -r requirements.txt
python make_demo.py
python -m dicomseg.viewer demo_series
python -m pytest
```

| Command | What it does |
|---|---|
| `pip install -r requirements.txt` | Installs the packages the project needs |
| `python make_demo.py` | Creates a made-up practice scan, with no patient data |
| `python -m dicomseg.viewer demo_series` | Opens that scan in the viewer |
| `python -m pytest` | Runs automatic checks that the code works |

On a Mac, you may need to type `python3` instead of `python`.

## Controls

- **slice:** moves through the scan.
- **center** and **width:** change the brightness and contrast.
- **tolerance:** sets how different a pixel can be from the clicked spot and still be included.
- **Filters** (gamma, equalise, gaussian, median, sharpen): change how the image looks, to smooth noise or bring out detail.
- **Otsu:** replaces the current slice's marked area with the largest bright region.
- **Clear:** removes the marked area.
- **Save mask:** saves the marked area to `mask.npy`.

## Limits

- Works with greyscale, single-frame images only.
- Region growing is slow on large scans and can spill into neighbouring tissue.
- Tested on synthetic data only.
- This is not a medical device. Never upload patient files.

## Licence

MIT, see [LICENSE](LICENSE).
