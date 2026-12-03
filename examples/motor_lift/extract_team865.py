from wpiread import entries
import struct, csv, sys, json
import numpy as np
from pathlib import Path

for alias in sys.argv[1:]:
    stream = alias + ".wpilog"
    ch = {}
    meta = {}
    for key, t, data in entries(stream):
        if not key:
            continue
        name, typ, _ = key
        if name.startswith("/RealMetadata/"):
            meta[name] = data.decode("utf-8", "ignore")
        if not (
            name.startswith("/Elevator/inputs/")
            or name in ("/DriverStation/Enabled", "/DriverStation/Autonomous")
        ):
            continue
        if typ == "boolean":
            v = float(data[0])
        elif typ in ("double", "double[]") and len(data) >= 8:
            v = struct.unpack_from("<d", data)[0]
        else:
            continue
        ch.setdefault(name.split("/")[-1], []).append((t, v))

    def arr(k):
        return np.asarray(ch[k])

    enabled = arr("Enabled")
    auto = arr("Autonomous")

    def sample(k, t):
        a = arr(k)
        idx = np.searchsorted(a[:, 0], t, side="right") - 1
        if (idx < 0).any():
            raise ValueError("uninitialized " + k)
        return a[idx, 1]

    starts = [t for t, v in enabled if v and sample("Autonomous", np.array([t]))[0]]
    if not starts:
        print(alias, "no enabled autonomous")
        continue
    t0 = starts[0]
    t1 = next(t for t, v in enabled if t > t0 and not v)
    blocks = {"auto": (t0, min(t0 + 15, t1))}
    tele = [t for t, v in enabled if v and t > t1]
    if tele:
        blocks["teleop"] = (
            tele[0],
            min(
                tele[0] + 120,
                next((t for t, v in enabled if t > tele[0] and not v), tele[0] + 120),
            ),
        )
    for mode, (a, b) in blocks.items():
        tm = np.arange(a, b, 0.02)
        keys = [
            "AppliedVolts",
            "PositionMeters",
            "VelocityMetersPerSec",
            "TorqueCurrentAmps",
            "TempCelsius",
        ]
        values = [sample(k, tm) for k in keys]
        with open(alias + "-" + mode + ".csv", "w") as f:
            w = csv.writer(f)
            w.writerow(
                [
                    "time_s",
                    "voltage_V",
                    "position_m",
                    "speed_m_s",
                    "current_A",
                    "case_C",
                ]
            )
            w.writerows(zip(tm - tm[0], *values))
        print(alias, mode, len(tm), meta.get("/RealMetadata/GitSHA"), (a, b))
        if alias == "team865":
            print("training channel ranges", [(x.min(), x.max()) for x in values])
