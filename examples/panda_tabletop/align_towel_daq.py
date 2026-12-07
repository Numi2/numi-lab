"""Resolve synchronous bridge readings into world-frame forces on the two Panda jaws."""
import argparse
import bisect
import csv
import json
import math
from pathlib import Path
from capture_towel_daq import SIDES, ensure, file_id


def table(path, columns):
    with path.open(newline="") as f:
        data = csv.DictReader(f)
        ensure(all(k in (data.fieldnames or []) for k in ["t_s", *columns]), "Missing channels in " + str(path))
        times, rows = [], []
        for row in data:
            t = float(row["t_s"])
            values = [float(row[k]) for k in columns]
            ensure(math.isfinite(t) and (not times or t > times[-1]) and all(map(math.isfinite, values)),
                   "Invalid timestamp or channel in " + str(path))
            times.append(t)
            rows.append(values)
    ensure(len(times)>1 and times[0]<=0 and times[-1]>=7, "Incomplete measured trajectory")
    return times, rows


def bracket(times, t):
    i = max(0, min(len(times)-2, bisect.bisect_right(times, t)-1))
    ensure(times[i] <= t <= times[i+1] and times[i+1]-times[i] <= .00505, "Missing measurement interval")
    return i, (t-times[i])/(times[i+1]-times[i])


def mix(a, b, w):
    return [x+w*(y-x) for x,y in zip(a,b)]


def norm(q):
    n = math.sqrt(sum(x*x for x in q))
    ensure(abs(n-1)<0.01, "Invalid measured sensor-frame orientation")
    return [x/n for x in q]


def pose_at(series, t, j):
    times, rows = series
    i, w = bracket(times,t)
    a, b = (v[7*j:7*j+7] for v in rows[i:i+2])
    qa, qb = norm(a[3:]), norm(b[3:])
    if sum(x*y for x,y in zip(qa,qb)) < 0:
        qb = [-v for v in qb]
    return mix(a[:3], b[:3], w), norm(mix(qa, qb, w))


def rotate(q, v):
    x,y,z,w=q
    a,b,c=v
    h,k,l=2*(y*c-z*b),2*(z*a-x*c),2*(x*b-y*a)
    return [a+w*h+y*l-z*k,b+w*k+z*h-x*l,c+w*l+x*k-y*h]


def align(loaded, empty, loaded_poses, empty_poses, out, max_m, max_deg):
    ensure(loaded.resolve()!=empty.resolve() and loaded_poses.resolve()!=empty_poses.resolve(),
           "Supply separately recorded loaded and unloaded runs")
    ensure(math.isfinite(max_m) and max_m>0 and math.isfinite(max_deg) and 0<max_deg<180,
           "Declare finite position and orientation tolerances")
    dirs = (loaded, empty)
    receipts = [json.loads((d / "decoded.json").read_text()) for d in dirs]
    ensure(receipts[0]["raw_sha256"] != receipts[1]["raw_sha256"] and
           receipts[0]["rig_sha256"] == receipts[1]["rig_sha256"], "Need independent captures using the same calibrated rig")
    for receipt, directory in zip(receipts, dirs):
        ensure(file_id(directory/"sensor-forces.csv")==receipt["force_sha256"] and
               file_id(directory/"control-events.csv")==receipt["events_sha256"], "Decoded capture changed")
    force_cols = [f"{s}_{a}_N" for s in SIDES for a in "xyz"]
    pose_cols = [f"{s}_{key}" for s in SIDES for key in ("x_m","y_m","z_m","qx","qy","qz","qw")]
    (lt, lf), (et, ef) = (table(d/"sensor-forces.csv", force_cols) for d in dirs)
    poses = [table(p,pose_cols) for p in (loaded_poses,empty_poses)]
    times = [0.0, *(t for t in lt if 0<t<7), 7.0]
    result = []
    max_pos = max_angle = 0.
    for t in times:
        il, wl = bracket(lt,t)
        ie, we = bracket(et,t)
        l, e = mix(lf[il],lf[il+1],wl), mix(ef[ie],ef[ie+1],we)
        row = [t]
        for j in range(2):
            a,q = pose_at(poses[0],t,j)
            b,other = pose_at(poses[1],t,j)
            pos = math.dist(a,b)
            cosine = abs(sum(x*y for x,y in zip(q,other)))
            angle = math.degrees(2*math.acos(min(1,cosine)))
            max_pos, max_angle = max(max_pos,pos), max(max_angle,angle)
            ensure(pos<=max_m and angle<=max_deg, "Unloaded baseline departed from measured pad path")
            row.extend(a)
            row.extend(rotate(q,[l[k]-e[k] for k in range(3*j,3*j+3)]))
        result.append(row)
    out.mkdir(exist_ok=False, parents=True)
    with (out/"bilateral.csv").open("x",newline="") as f:
        w=csv.writer(f)
        w.writerow(["t_s", *(f"{s}_{a}_{unit}" for s in SIDES for unit in ("m","N") for a in "xyz")])
        w.writerows(result)
    (out/"control-events.csv").write_bytes((loaded/"control-events.csv").read_bytes())
    evidence=dict(source=[r["source"] for r in receipts],raw_sha256=[r["raw_sha256"] for r in receipts],
                  poses_sha256=list(map(file_id,(loaded_poses,empty_poses))),rig_sha256=receipts[0]["rig_sha256"],
                  pose_limits=[max_m,max_deg],worst_baseline_position_m=max_pos,worst_baseline_angle_deg=max_angle,
                  bilateral_sha256=file_id(out/"bilateral.csv"),control_events_sha256=file_id(out/"control-events.csv"))
    (out/"alignment.json").write_text(json.dumps(evidence,indent=2)+"\n")
    return evidence


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("loaded", "unloaded", "loaded_poses", "unloaded_poses", "output"):
        p.add_argument(key,type=Path)
    p.add_argument("--max-baseline-position-m",required=True,type=float)
    p.add_argument("--max-baseline-angle-deg",required=True,type=float)
    a=p.parse_args()
    print(json.dumps(align(a.loaded,a.unloaded,a.loaded_poses,a.unloaded_poses,a.output,
                           a.max_baseline_position_m,a.max_baseline_angle_deg)))
