import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, RadioButtons, Button
from . import enhance, segment
from .io import load


class Viewer:
    def __init__(self, volume, spacing, win):
        self.vol, self.spacing = volume, spacing
        self.mask = np.zeros(volume.shape, bool)
        self.fig, self.ax = plt.subplots(figsize=(9, 7))
        self.fig.subplots_adjust(left=0.25, bottom=0.25)
        self.ax.axis("off")

        def slider(y, label, lo, hi, value, **kw):
            s = Slider(self.fig.add_axes([0.3, y, 0.55, 0.03]), label, lo, hi, valinit=value, **kw)
            s.on_changed(lambda _: self.draw())
            return s

        span = float(np.ptp(volume)) or 1.0
        n = len(volume)
        self.z = slider(0.16, "slice", 0, max(n - 1, 1), n // 2, valstep=1)
        self.center = slider(0.12, "center", float(volume.min()), float(volume.max()) + 1, win[0])
        self.width = slider(0.08, "width", 1, 2 * span + 1, win[1])
        self.tol = slider(0.04, "tolerance", 0, span / 2, span / 20)
        self.filter = RadioButtons(self.fig.add_axes([0.02, 0.5, 0.18, 0.3]), list(enhance.FILTERS))
        self.filter.on_clicked(lambda _: self.draw())
        self.buttons = []
        for i, (label, action) in enumerate([("Otsu", self.run_otsu), ("Clear", self.clear), ("Save mask", self.save)]):
            b = Button(self.fig.add_axes([0.02, 0.38 - 0.07 * i, 0.18, 0.05]), label)
            b.on_clicked(lambda _, f=action: f())
            self.buttons.append(b)
        self.fig.canvas.mpl_connect("button_press_event", self.on_click)
        self.image = self.overlay = None
        self.draw()

    @property
    def index(self):
        return min(int(self.z.val), len(self.vol) - 1)

    def draw(self):
        k = self.index
        img = enhance.window(self.vol[k], self.center.val, self.width.val)
        img = enhance.FILTERS[self.filter.value_selected](img)
        rgba = np.zeros(img.shape + (4,))
        rgba[self.mask[k]] = (1, 0, 0, 0.4)
        if self.image is None:
            aspect = self.spacing[1] / self.spacing[2]
            self.image = self.ax.imshow(img, cmap="gray", vmin=0, vmax=1, aspect=aspect)
            self.overlay = self.ax.imshow(rgba, aspect=aspect)
        else:
            self.image.set_data(img)
            self.overlay.set_data(rgba)
        self.ax.set_title(f"slice {k + 1}/{len(self.vol)}   segmented {segment.size_mm(self.mask, self.spacing) / 1000:.2f} mL")
        self.fig.canvas.draw_idle()

    def on_click(self, event):
        toolbar = getattr(self.fig.canvas, "toolbar", None)
        if event.inaxes is not self.ax or event.xdata is None or (toolbar and toolbar.mode):
            return
        self.grow(int(round(event.ydata)), int(round(event.xdata)))

    def grow(self, row, col):
        """3D region growing from a clicked point."""
        if 0 <= row < self.vol.shape[1] and 0 <= col < self.vol.shape[2]:
            self.mask |= segment.region_grow(self.vol, (self.index, row, col), self.tol.val)
            self.draw()

    def run_otsu(self):
        """Threshold the current slice and keep the largest bright region."""
        img = self.vol[self.index]
        self.mask[self.index] = segment.largest_component(segment.opening(img > segment.otsu(img)))
        self.draw()

    def clear(self):
        self.mask[:] = False
        self.draw()

    def save(self, path="mask.npy"):
        np.save(path, self.mask)
        print("saved", path)


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: python -m dicomseg.viewer <file.dcm or series folder>")
    viewer = Viewer(*load(sys.argv[1]))  # keep a reference so the widgets stay alive
    plt.show()


if __name__ == "__main__":
    main()
