"""Contact shape, optical deformation relative to the training camera background, and spatial histograms."""

from pathlib import Path
import io
import sys
import zipfile
import numpy as np
from PIL import Image


def image(z, name):
    return np.asarray(Image.open(io.BytesIO(z.read(name))))


def catalog(z, split):
    paths = {
        int(Path(n).stem): n
        for n in z.namelist()
        if n.startswith(f"force_digit_dataset/{split}/images/") and n.endswith(".png")
    }
    return paths


def background(z):
    paths = catalog(z, "train")
    ids = np.random.default_rng(52).choice(sorted(paths), 192, replace=False)
    images = [image(z, paths[i]) for i in ids]
    return np.median(images, axis=0).astype(np.float32)


def encode(dep, rgb, bg):
    mask = dep > 0
    weighted = dep.astype(np.float32)
    delta = rgb.astype(np.float32) - bg
    # Keep grid coordinates in the calibrated sensor frame.
    h, w = mask.shape
    fields = np.dstack((weighted, mask, delta, np.abs(delta)))
    grid = fields.reshape(8, h // 8, 6, w // 6, 8).mean(axis=(1, 3)).ravel()
    gy, gx = np.gradient(weighted)
    sl = np.hypot(gy, gx)
    vals = sl[mask]
    ys, xs = np.where(mask)
    if len(vals):
        dv = delta[mask]
        shape = [
            *np.percentile(vals, [25, 50, 75, 90, 99]),
            sl.sum(),
            *np.percentile(dv, [5, 25, 50, 75, 95], axis=0).ravel(),
            *(np.abs(dv).sum(axis=0)),
            np.mean((xs - xs.mean()) * (ys - ys.mean())),
        ]
    else:
        shape = [0.0] * 25
    return np.r_[shape, grid]


def run(split):
    with zipfile.ZipFile("digit.zip") as z:
        paths = catalog(z, split)
        if split == "train":
            np.save("jaw-background.npy", background(z))
        bg = np.load("jaw-background.npy")
        rows = []
        for i, path in sorted(paths.items()):
            dep = image(
                z, f"force_digit_dataset/{split}/filt_img_depth/depth_img_{i}.png"
            )
            rows.append(encode(dep, image(z, path), bg))
        np.savez_compressed(
            "jaw-spatial-" + split + ".npz",
            ids=sorted(paths),
            features=np.stack(rows).astype("f4"),
        )


if __name__ == "__main__":
    for s in sys.argv[1:]:
        run(s)
