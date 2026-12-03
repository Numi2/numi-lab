from wpiread import entries
from pathlib import Path
import numpy as np, csv, struct

channels = {}
intervals = []
for k, t, b in entries("elevator_sysid.wpilog"):
    if not k:
        continue
    n = k[0]
    if n.startswith("sysid-test-state"):
        s = b.decode()
        if not intervals or s != intervals[-1][1]:
            intervals.append((t, s))
    elif "elevator-left-SysId" in n or "elevator-right-SysId" in n:
        channels.setdefault(n, []).append((t, struct.unpack("<d", b)[0]))
for i, (t, s) in enumerate(intervals[:-1]):
    if s == "none":
        continue

    def channel(n):
        return np.array(channels[n + "-elevator-left-SysIdVerticalElevator"])

    pos = channel("position")
    x = pos[(pos[:, 0] >= t) & (pos[:, 0] < intervals[i + 1][0])]
    if len(x) < 2:
        continue
    vals = [np.interp(x[:, 0], *channel(k).T) for k in ("voltage", "velocity")]
    with open(s + ".csv", "w") as f:
        w = csv.writer(f)
        w.writerow(["time_s", "voltage_V", "position_m", "speed_m_s"])
        w.writerows(zip(x[:, 0] - x[0, 0], vals[0], x[:, 1], vals[1]))
    if s.startswith("quasi"):
        print(s, len(x), x[[0, -1]].tolist(), [(v.min(), v.max()) for v in vals])
