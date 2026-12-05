"""Reduce independently measured tactile images to deformation and contact footprint features."""

import csv
import io
import sys
import zipfile
import re
from pathlib import Path
import numpy as np
from PIL import Image


def extract(archive, split, out):
    with zipfile.ZipFile(archive) as f, out.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "id",
                "N",
                "active",
                "cx",
                "cy",
                "sx",
                "sy",
                "max",
                "mean",
                "rms",
                "p50",
                "p80",
                "p95",
                "p99",
            ]
            + [f"area{i}" for i in (4, 8, 16, 32, 64, 96, 128, 160)]
            + [f"rgb{i}" for i in range(9)]
        )
        ns = f.namelist()
        prefix = "force_digit_dataset/" + split + "/"
        rgb_prefix = next(
            n.rsplit("/", 1)[0]
            for n in ns
            if n.startswith(prefix) and "/images/" in n and n.endswith(".png")
        )
        rp = {
            int(Path(n).stem): n
            for n in ns
            if n.startswith(rgb_prefix + "/") and n.endswith(".png")
        }
        for n in ns:
            if not n.startswith(prefix + "filt_img_depth/") or not n.endswith(".png"):
                continue
            i = int(re.search(r"_(\d+)\.png$", n)[1])
            a = np.array(Image.open(io.BytesIO(f.read(n))))
            yy, xx = np.nonzero(a)
            v = a[yy, xx].astype(float)
            label = np.fromstring(
                f.read(prefix + "forces/force_" + str(i) + ".txt"), sep="\n"
            )
            # First scalar is the independently measured normal force.
            assert len(label) == 10 and np.isfinite(label).all(), (i, label)
            rgb = np.array(Image.open(io.BytesIO(f.read(rp[i]))).convert("RGB"))[
                yy, xx
            ].astype(float)
            vals = (
                [
                    len(v),
                    xx.mean(),
                    yy.mean(),
                    xx.std(),
                    yy.std(),
                    v.max(),
                    v.mean(),
                    np.sqrt(np.mean(v * v)),
                    *np.percentile(v, [50, 80, 95, 99]),
                    *[int(np.sum(v >= k)) for k in (4, 8, 16, 32, 64, 96, 128, 160)],
                    *rgb.mean(axis=0),
                    *rgb.std(axis=0),
                    *np.percentile(rgb, 90, axis=0),
                ]
                if len(v)
                else [0] * 29
            )
            writer.writerow([i, label[0], *vals])


if __name__ == "__main__":
    for split in sys.argv[1:]:
        extract(Path("digit.zip"), split, Path("jaw-" + split + ".csv"))
