"""Estimate normal force from a calibrated DIGIT fingertip image stream.

fit uses AUROVA's training and development splits. evaluate uses the original
test images. estimate converts a CSV with time_s,image into timestamped newtons.
"""

import argparse
import csv
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
from digit_response import calibrate, predict, prepare
from PIL import Image

FORMAT = "numi.aurova-digit-spatial.v1"
ARCHIVE_SHA256 = "0a30dfbd3be02afa31f22b7cb98f4dcbf8cc51e955c9958a10c93727a785158c"


def features(image):
    if image.size != (240, 320):
        raise ValueError(
            "Expected a 240 by 320 DIGIT image in the calibrated orientation"
        )
    cells = np.asarray(image.convert("RGB")).reshape(8, 40, 8, 30, 3)
    moments = np.concatenate((cells.mean((1, 3)).ravel(), cells.std((1, 3)).ravel()))
    return (moments / 255.0).astype(np.float32)


def display_image(image):
    small = image.resize((180, 240), Image.Resampling.BILINEAR)
    buffer = io.BytesIO()
    small.save(buffer, format="JPEG", quality=75, subsampling=2)
    buffer.seek(0)
    with Image.open(buffer) as preview:
        return preview.convert("RGB").resize((240, 320), Image.Resampling.BILINEAR)


def samples(archive, split, *, augment=False, exclude=()):
    x, y, hashes, numbers = [], [], set(), []
    paths = sorted(
        n for n in archive.namelist() if f"/{split}/images/" in n and n.endswith(".png")
    )
    for name in paths:
        raw = archive.read(name)
        identity = hashlib.sha256(raw).hexdigest()
        if identity in exclude:
            continue
        hashes.add(identity)
        path = Path(name)
        force_file = path.parent.parent / "forces" / f"force_{path.stem}.txt"
        numbers.extend([int(path.stem)] * (2 if augment else 1))
        force = float(archive.read(str(force_file)).splitlines()[0])
        if not np.isfinite(force):
            raise ValueError(f"Invalid force in {force_file}")
        with Image.open(io.BytesIO(raw)) as source:
            image = source.convert("RGB")
            x.append(features(image))
            y.append(force)
            if augment:
                x.append(features(display_image(image)))
                y.append(force)
    if not x:
        raise ValueError(f"No eligible {split} images")
    return np.asarray(x, dtype=np.float64), np.asarray(y), hashes, numbers


def fit(archive):
    train, target, seen, numbers = samples(archive, "train", augment=True)
    dev, validation, eligible, _ = samples(archive, "dev", augment=True, exclude=seen)
    raw_train, raw_dev = train, dev
    mean = train.mean(axis=0)
    spread = np.maximum(train.std(axis=0), 1e-6)
    train = (train - mean) / spread
    dev = (dev - mean) / spread
    baseline = target.mean()
    covariance = train.T @ train / len(train)
    eig, basis = np.linalg.eigh(covariance)
    direction = basis.T @ (train.T @ (target - baseline) / len(train))
    candidates = []
    for penalty in (0.003, 0.03, 0.3, 3.0, 30.0, 300.0):
        coef = basis @ (direction / (np.maximum(eig, 0) + penalty))
        mse = np.mean((dev @ coef + baseline - validation) ** 2)
        candidates.append((mse, penalty, coef))
    _, penalty, coef = min(candidates, key=lambda item: item[0])
    weights = coef / spread
    bias = float(baseline - mean @ weights)
    response = calibrate(
        raw_train, target, numbers, raw_dev, validation, raw_dev @ weights + bias
    )
    return {
        "format": "numi.aurova-digit-response.v2",
        "response": response,
        "archiveSHA256": ARCHIVE_SHA256,
        "trainImages": len(seen),
        "eligibleDevImages": len(eligible),
        "ridge": penalty,
        "weights": weights.tolist(),
        "bias": bias,
    }


def load_model(path):
    m = json.loads(path.read_text())
    weights = np.asarray(m["weights"], dtype=float)
    bias = float(m["bias"])
    if (
        m.get("format") not in (FORMAT, "numi.aurova-digit-response.v2")
        or m.get("archiveSHA256") != ARCHIVE_SHA256
        or weights.shape != (384,)
        or not np.isfinite(weights).all()
        or not np.isfinite(bias)
    ):
        raise ValueError("Invalid DIGIT calibration profile")
    response = prepare(m["response"]) if m["format"] != FORMAT else None
    return weights, bias, response


def estimate(model, capture, view="raw"):
    rows = []
    with capture.open(newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"time_s", "image"} <= set(reader.fieldnames or []):
            raise ValueError("Expected time_s and image columns")
        for record in reader:
            t = float(record["time_s"])
            if not np.isfinite(t) or (rows and t <= rows[-1][0]):
                raise ValueError(
                    "Frame timestamps must be finite and strictly increasing"
                )
            with Image.open(capture.parent / record["image"]) as image:
                rows.append((t, float(predict(features(image), model, view))))
    if not rows:
        raise ValueError("Expected at least one image")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command, fields in (
        ("fit", ("archive", "profile")),
        ("evaluate", ("archive", "profile")),
        ("estimate", ("profile", "capture", "output")),
    ):
        sub = commands.add_parser(command)
        for name in fields:
            sub.add_argument(name, type=Path)
        if command == "estimate":
            sub.add_argument(
                "--view",
                choices=("raw", "display"),
                default="raw",
                help="Imaging path used to calibrate the readout",
            )
    args = parser.parse_args()
    if args.command == "estimate":
        if args.output.resolve() in (args.capture.resolve(), args.profile.resolve()):
            parser.error("Choose a separate output CSV")
        rows = estimate(load_model(args.profile), args.capture, args.view)
        with args.output.open("w", newline="") as stream:
            out = csv.writer(stream)
            out.writerow(("time_s", "digit_estimated_normal_N"))
            out.writerows(rows)
        return
    if args.archive.resolve() == args.profile.resolve():
        parser.error("Choose separate archive and profile files")
    with args.archive.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != ARCHIVE_SHA256:
            parser.error("Archive differs from the calibrated AUROVA corpus")
    with zipfile.ZipFile(args.archive) as archive:
        if args.command == "fit":
            args.profile.write_text(
                json.dumps(fit(archive), indent=2, allow_nan=False) + "\n"
            )
        else:
            model = load_model(args.profile)
            x, y, _, _ = samples(archive, "test")
            error = predict(x, model) - y
            json.dump(
                {
                    "images": len(error),
                    "meanAbsoluteErrorN": float(np.abs(error).mean()),
                    "rmsErrorN": float(np.sqrt(np.mean(error**2))),
                    "biasN": float(error.mean()),
                },
                sys.stdout,
                allow_nan=False,
            )
            print()


if __name__ == "__main__":
    main()
