import matplotlib
matplotlib.use("Agg")
import numpy as np
import pytest
from make_demo import make
from dicomseg import enhance, segment
from dicomseg.io import load
from dicomseg.viewer import Viewer


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    folder = tmp_path_factory.mktemp("series")
    lesion = make(folder)
    return load(folder), lesion


def test_load(demo):
    (vol, spacing, win), lesion = demo
    assert vol.shape == (12, 96, 96) and spacing == (3.0, 0.8, 0.8) and win == (40, 400)
    assert abs(vol[0, 0, 0] + 1000) < 40 and vol[lesion].mean() > 190


def test_empty_folder(tmp_path):
    with pytest.raises(ValueError):
        load(tmp_path)


def test_enhancement():
    img = np.random.default_rng(1).random((20, 30))
    for f in enhance.FILTERS.values():
        out = f(img)
        assert out.shape == img.shape and out.min() >= -1e-9 and out.max() <= 1 + 1e-9
    spike = np.zeros((9, 9)); spike[4, 4] = 1
    assert enhance.median(spike).max() == 0
    assert np.isclose(enhance.gaussian(spike).sum(), 1)
    assert np.allclose(enhance.window(np.array([0, 50, 100]), 50, 100), [0, 0.5, 1])


def test_segmentation():
    img = np.zeros((20, 20)); img[2:10, 2:10] = 1; img[15:17, 15:17] = 1
    assert 0 < segment.otsu(img) < 1
    big = segment.largest_component(img > 0.5)
    assert big.sum() == 64
    assert (segment.region_grow(img, (3, 3), 0.1) == big).all()
    assert segment.opening(np.eye(10, dtype=bool)).sum() == 0
    assert segment.dice(big, big) == 1 and segment.size_mm(big, (3, 0.5, 0.5)) == 16


def test_viewer(demo, tmp_path):
    (vol, spacing, win), lesion = demo
    v = Viewer(vol, spacing, win)
    v.tol.set_val(60)
    v.grow(38, 58)
    assert segment.dice(v.mask, lesion) > 0.95
    for name in enhance.FILTERS:
        v.filter.set_active(list(enhance.FILTERS).index(name))
    v.save(tmp_path / "m.npy")
    assert (np.load(tmp_path / "m.npy") == v.mask).all()
    v.clear()
    assert not v.mask.any()
    v.run_otsu()
    assert v.mask[v.index].any()
