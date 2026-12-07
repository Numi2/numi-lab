from wpiread import entries
import argparse, csv, struct
import numpy as np

parser = argparse.ArgumentParser(description="Extract motor-driven lift trials from Team 865 WPILogs.")
parser.add_argument("--logger-time", action="store_true", help="Sample at original logged control frames instead of a uniform 20 ms grid.")
parser.add_argument("--allow-partial-tail", action="store_true", help="Read only complete records if a log ends mid-record. Requires logger time and proof of coverage through every scored interval.")
parser.add_argument("aliases", nargs="+", help="WPILog paths without the .wpilog suffix")
args = parser.parse_args()
if args.allow_partial_tail and not args.logger_time:
    parser.error("--allow-partial-tail requires --logger-time")
for alias in args.aliases:
    stream = alias + ".wpilog"
    ch = {}
    meta = {}
    clock = []
    for key, t, data in entries(stream, allow_partial_tail=args.allow_partial_tail):
        if not key:
            continue
        name, typ, _ = key
        if name == "/Timestamp":
            clock.append(t)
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
        short = name.split("/")[-1]
        ch.setdefault(short, []).append((t, v))
        if typ == "double[]" and short in ("AppliedVolts", "TorqueCurrentAmps") and len(data) >= 16:
            ch.setdefault(short + "Follower", []).append((t, struct.unpack_from("<d", data, 8)[0]))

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
        if args.logger_time:
            if args.allow_partial_tail and (not clock or clock[-1] < b):
                raise ValueError(f"Log ends before the end of {alias} {mode}")
            tm = np.asarray([t for t in clock if a <= t < b])
            if len(tm) < 2 or tm[0] != a or not np.all(np.diff(tm) > 0):
                raise ValueError(f"Invalid logger clock in {alias} {mode}")
        else:
            tm = np.arange(a, b, 0.02)
        keys = [
            "AppliedVolts",
            "PositionMeters",
            "VelocityMetersPerSec",
            "TorqueCurrentAmps",
            "TempCelsius",
        ]
        fields = ["time_s", "voltage_V", "position_m", "speed_m_s", "current_A", "case_C"]
        if args.logger_time:
            for key, field in (("AppliedVoltsFollower", "follower_voltage_V"),
                               ("TorqueCurrentAmpsFollower", "follower_current_A")):
                if key in ch:
                    keys.append(key)
                    fields.append(field)
        values = [sample(k, tm) for k in keys]
        with open(alias + "-" + mode + ".csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(fields)
            w.writerows(zip(tm - tm[0], *values))
        print(alias, mode, len(tm), meta.get("/RealMetadata/GitSHA"), (a, b))
        if alias == "team865":
            print("training channel ranges", [(x.min(), x.max()) for x in values])
