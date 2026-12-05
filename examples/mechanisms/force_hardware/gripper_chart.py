"""Check static drive-force response against identifiable curves from the 2F-140 manual.
Never infer values for occluded curves. Values are digitized figure ordinates.
"""

from pathlib import Path
import io
import csv
import sys
import json
import hashlib
import numpy as np
from PIL import Image

SOURCES = [
    (393, "steel220HV", 160),
    (395, "al6061", 160),
    (399, "silicone60A", 160),
    (401, "silicone40A", 120),
    (406, "neoprene10A", 100),
    (408, "polyurethane30OO", 50),
]
SETTINGS = [0, 1, 50, 100, 127, 128, 150, 200, 255]
COLORS = [
    (91, 155, 213),
    (237, 125, 49),
    (165, 165, 165),
    (255, 192, 0),
    (68, 114, 196),
    (112, 173, 71),
    (37, 94, 145),
    (158, 72, 14),
    (99, 99, 99),
]


def centers(index):
    return np.array(
        [
            v.mean()
            for v in np.split(index, np.where(np.diff(index) > 1)[0] + 1)
            if len(v)
        ]
    )


def extract(pdf, out):
    import pymupdf

    if (
        hashlib.sha256(pdf.read_bytes()).hexdigest()
        != "d1f40389eaad876b2940f0dae5a2fbcfdfe8893f4541d148017035ce304745ca"
    ):
        raise ValueError("Unexpected manual edition or PDF bytes")
    doc = pymupdf.open(pdf)
    rows = []
    for img, mat, high in SOURCES:
        a = np.array(
            Image.open(io.BytesIO(doc.extract_image(img)["image"])), dtype="i2"
        )
        alpha = np.array(Image.open(io.BytesIO(doc.extract_image(img - 1)["image"])))
        gx = centers(
            np.flatnonzero((alpha[80:460] > 0).sum(axis=0)[650:1150] > 210) + 650
        )[-6:]
        gy = centers(np.flatnonzero((alpha[:, 745:1055] > 0).sum(axis=1) > 290))
        assert 385 < gx[-1] - gx[0] < 430 and 325 < gy[-1] - gy[0] < 400
        for cmd, color in zip(SETTINGS, COLORS):
            loc = (abs(a - color).max(axis=-1) <= 4) & (alpha >= 160)
            for speed in [0, 100, 127, 255]:
                xp = np.interp(speed, [0, 50, 100, 150, 200, 255], gx)
                # Fit the nearest visible segment to the register abscissa, within four pixels.
                yy, xx = np.where(loc[:, max(0, int(xp) - 4) : int(xp) + 5])
                xx = xx + int(xp) - 4
                keep = (yy >= gy[0]) & (yy <= gy[-1]) & (xx >= gx[0]) & (xx <= gx[-1])
                yy, xx = yy[keep], xx[keep]
                if (
                    len(np.unique(xx)) < 3
                    or np.min(abs(xx - xp)) > 2.1
                    or np.ptp(yy) > 13
                ):
                    continue
                slope, intercept = np.polyfit(xx - xp, yy, 1)
                force = high * (gy[-1] - intercept) / (gy[-1] - gy[0])
                rows.append(
                    [mat, speed, cmd, float(force), float(2 * high / (gy[-1] - gy[0]))]
                )
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["material", "rSP", "rFR", "loadcell_N", "two_pixel_N"])
        w.writerows(rows)


def evaluate(source):
    rows = list(csv.DictReader(open(source)))
    result = []
    for mat in sorted({q["material"] for q in rows}):
        for speed in [0, 100, 127, 255]:
            r = {
                int(q["rFR"]): float(q["loadcell_N"])
                for q in rows
                if q["material"] == mat and int(q["rSP"]) == speed
            }
            for lo, hi, tests in [(0, 127, [1, 50, 100]), (128, 255, [150, 200])]:
                if not {lo, hi} <= r.keys():
                    continue
                for c in tests:
                    if c not in r:
                        continue
                    v = float(np.interp(c, [lo, hi], [r[lo], r[hi]]))
                    result.append(
                        dict(
                            material=mat,
                            speed=speed,
                            setting=c,
                            measured=r[c],
                            predicted=v,
                            error=v - r[c],
                        )
                    )
    assert result
    e = np.array([q["error"] for q in result])
    print(len(rows), len(result), np.mean(abs(e)), np.max(abs(e)))
    Path("jaw-register-results.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    if sys.argv[1] == "extract":
        extract(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        evaluate(Path(sys.argv[2]))
