"""Resolve synchronous bridge readings into world-frame forces on the two Panda jaws."""
import argparse
import bisect
import csv
import json
import math
from pathlib import Path
from capture_towel_daq import SIDES, ensure, file_id


def control_times(path):
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        ensure(reader.fieldnames and {"index", "t_s"}.issubset(reader.fieldnames),
               "Expected index and t_s in control acknowledgements: " + str(path))
        times = []
        for index, row in enumerate(reader):
            time = float(row["t_s"])
            ensure(int(row["index"]) == index and math.isfinite(time)
                   and (not times or time > times[-1]),
                   f"Invalid control acknowledgement {index} in {path}")
            times.append(time)
    ensure(len(times) == 350, "Expected all 350 control acknowledgements in " + str(path))
    return times


def fit_pose_clock(controller_events, daq_events, max_residual_s, max_drift_ppm):
    controller = control_times(controller_events)
    daq = control_times(daq_events)
    # Fit elapsed seconds so large controller epochs do not dominate the fit.
    x = [t - controller[0] for t in controller]
    y = [t - daq[0] for t in daq]
    x_mean, y_mean = math.fsum(x) / len(x), math.fsum(y) / len(y)
    variance = math.fsum((t - x_mean)**2 for t in x)
    ensure(variance > 0 and math.isfinite(variance), "Invalid controller clock span")
    slope = math.fsum((a - x_mean)*(b - y_mean) for a, b in zip(x, y)) / variance
    intercept = daq[0] + y_mean - slope*x_mean
    drift = (slope - 1)*1e6
    ensure(math.isfinite(drift) and abs(drift) <= max_drift_ppm,
           f"Controller clock drift {drift:.3f} ppm exceeds {max_drift_ppm:g} ppm in {controller_events}")
    residuals = [intercept + slope*t - observed for t, observed in zip(x, daq)]
    worst = max(range(len(residuals)), key=lambda i: abs(residuals[i]))
    residual = abs(residuals[worst])
    ensure(residual <= max_residual_s,
           f"Control {worst} clock residual {residual*1000:.3f} ms exceeds {max_residual_s*1000:g} ms in {controller_events}")
    return dict(mode="paired_acknowledgements", controls=len(controller), controller_origin_s=controller[0],
                daq_at_controller_origin_s=intercept, daq_seconds_per_controller_second=slope,
                drift_ppm=drift, max_residual_s=residual, worst_control_index=worst,
                rms_residual_s=math.sqrt(math.fsum(v*v for v in residuals)/len(residuals)),
                max_allowed_residual_s=max_residual_s, max_allowed_drift_ppm=max_drift_ppm,
                controller_events_sha256=file_id(controller_events), daq_events_sha256=file_id(daq_events))


def table(path, columns, clock=None, max_gap_s=.00505, tracking_columns=()):
    with path.open(newline="") as f:
        data = csv.DictReader(f)
        ensure(all(k in (data.fieldnames or []) for k in ["t_s", *columns, *tracking_columns]), "Missing channels in " + str(path))
        times, rows = [], []
        for row in data:
            for key in tracking_columns:
                ensure(row[key] == "1", f"Missing measured marker {key} at {row['t_s']} s in {path}")
            t = float(row["t_s"])
            if clock:
                t = clock["daq_at_controller_origin_s"] + (t - clock["controller_origin_s"])*clock["daq_seconds_per_controller_second"]
            values = [float(row[k]) for k in columns]
            ensure(math.isfinite(t) and (not times or t > times[-1]) and all(map(math.isfinite, values)),
                   "Invalid timestamp or channel in " + str(path))
            times.append(t)
            rows.append(values)
    ensure(len(times)>1 and times[0]<=0 and times[-1]>=7,
           f"{path} must cover the full 0–7 s fold in acquisition time; retain pose samples before and after the fold")
    for start, end in zip(times, times[1:]):
        if end > 0 and start < 7:
            ensure(end-start <= max_gap_s,
                   f"Missing measurement interval in {path} from {start:.6f} to {end:.6f} s")
    return times, rows


def bracket(times, t):
    i = max(0, min(len(times)-2, bisect.bisect_right(times, t)-1))
    if t == times[i]:
        return i, 0.
    if t == times[i+1]:
        return i, 1.
    ensure(times[i] <= t <= times[i+1] and times[i+1]-times[i] <= .00505,
           f"Missing measurement interval at {t:.6f} s (available {times[i]:.6f}–{times[i+1]:.6f} s)")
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
    cosine = sum(x*y for x,y in zip(qa,qb))
    if cosine < 0:
        qb = [-v for v in qb]
        cosine = -cosine
    if cosine > .9995:
        orientation = norm(mix(qa, qb, w))
    else:
        angle = math.acos(cosine)
        weights = [math.sin(fraction*angle)/math.sin(angle) for fraction in (1-w, w)]
        orientation = [weights[0]*x + weights[1]*y for x,y in zip(qa, qb)]
    return mix(a[:3], b[:3], w), orientation


def rotate(q, v):
    x,y,z,w=q
    a,b,c=v
    h,k,l=2*(y*c-z*b),2*(z*a-x*c),2*(x*b-y*a)
    return [a+w*h+y*l-z*k,b+w*k+z*h-x*l,c+w*l+x*k-y*h]


def read_marker_survey(path):
    survey = json.loads(path.read_bytes())
    def vector(data, key, count):
        values = data.get(key)
        ensure(isinstance(values, list) and len(values) == count and
               all(type(x) in (int, float) and math.isfinite(x) for x in values),
               f"Supply {count} finite survey values for {key}")
        return norm(values) if count == 4 else values

    ensure(isinstance(survey, dict) and survey.get("format") == "numi.marker-survey.v1" and
           isinstance(survey.get("survey_id"), str) and survey["survey_id"].strip(),
           "Identify the measured jaw marker survey")
    translation = vector(survey, "tracker_origin_in_world_m", 3)
    rotation = vector(survey, "world_from_tracker_xyzw", 4)
    mounts = []
    for side in SIDES:
        mount = survey.get(side)
        ensure(isinstance(mount, dict), "Missing marker survey for " + side)
        name = mount.get("marker_id")
        ensure(isinstance(name, str) and name.strip() == name and name, "Missing marker ID for " + side)
        mounts.append((name, vector(mount, "pad_center_in_marker_m", 3),
                       vector(mount, "marker_from_sensor_xyzw", 4)))
    ensure(mounts[0][0] != mounts[1][0], "Use a separate tracked rigid body for each jaw")
    return translation, rotation, mounts


def compose_rotation(a, b):
    # Active xyzw rotations. Apply b in its local frame, then a in its parent.
    x,y,z,w = a
    i,j,k,r = b
    return norm([w*i+x*r+y*k-z*j, w*j-x*k+y*r+z*i, w*k+x*j-y*i+z*r, w*r-x*i-y*j-z*k])


def measured_pad(series, t, j, survey):
    position, orientation = pose_at(series, t, j)
    if survey is None:
        return position, orientation
    origin, world_from_tracker, mounts = survey
    _, offset, marker_from_sensor = mounts[j]
    offset_in_tracker = rotate(orientation, offset)
    pad_in_tracker = [x+y for x,y in zip(position, offset_in_tracker)]
    center = [x+y for x,y in zip(origin, rotate(world_from_tracker, pad_in_tracker))]
    return center, compose_rotation(world_from_tracker, compose_rotation(orientation, marker_from_sensor))


def blank_residual(rows, rms_limit, peak_limit):
    """World-frame vector residual on two empty repeats over the entire fold."""
    ensure(all(type(v) in (int,float) and math.isfinite(v) and v > 0 for v in (rms_limit, peak_limit)),
           "Declare positive dynamic blank RMS and peak limits in newtons")
    ensure(len(rows) >= 2 and rows[0][0] == 0 and rows[-1][0] == 7,
           "Blank must cover the entire seven-second fold")
    results = {}
    for side, start in zip(SIDES, (4,10)):
        energy = 0.
        peak = -1.
        for i, row in enumerate(rows):
            vector = row[start:start+3]
            ensure(len(vector) == 3 and all(math.isfinite(v) for v in vector), "Invalid blank force vector")
            magnitude = math.hypot(*vector)
            if magnitude > peak:
                peak, peak_time = magnitude, row[0]
            if i:
                dt = row[0] - rows[i-1][0]
                ensure(0 < dt <= .000505, "Gap in dynamic blank")
                prev = rows[i-1][start:start+3]
                energy += dt * math.fsum(a*a + a*b + b*b for a,b in zip(prev,vector)) / 3
        rms = math.sqrt(energy / 7.)
        results[side] = dict(rms_N=rms, peak_N=peak, peak_s=peak_time,
                             passed=rms <= rms_limit and peak <= peak_limit)
    return dict(rms_limit_N=rms_limit, peak_limit_N=peak_limit, fingertips=results,
                passed=all(f["passed"] for f in results.values()))


def verify_blank(folder, evidence):
    with (folder/"alignment.json").open() as f:
        previous = json.load(f)
    ensure("empty_repeat" in previous and previous["rig_sha256"] == evidence["rig_sha256"]
           and previous["source"] == evidence["source"] and len(set(evidence["source"])) == 1,
           "Blank must use the same rig and acquisition source")
    ensure(previous.get("device_serial") == evidence.get("device_serial"), "Blank DAQ serial differs from this fold")
    ensure(previous["raw_sha256"][1] == evidence["raw_sha256"][1]
           and previous["poses_sha256"][1] == evidence["poses_sha256"][1]
           and len(set(previous["raw_sha256"] + evidence["raw_sha256"])) == 3,
           "Blank requires an independent repeat and the same unloaded baseline")
    ensure(previous["pose_clocks"]["unloaded"] == evidence["pose_clocks"]["unloaded"]
           and all(a <= b for a,b in zip(previous["pose_limits"],evidence["pose_limits"])),
           "Blank must use the same baseline clock and equally strict pose limits")
    ensure(previous.get("marker_survey_sha256") == evidence.get("marker_survey_sha256"),
           "Blank and fold require the same jaw marker survey")
    path = folder/"bilateral.csv"
    ensure(file_id(path) == previous["bilateral_sha256"], "Blank trace changed")
    with path.open(newline="") as f:
        reader = csv.reader(f)
        expected = ["t_s", *(f"{s}_{a}_{u}" for s in SIDES for u in ("m","N") for a in "xyz")]
        ensure(next(reader) == expected, "Invalid blank trace columns")
        rows = [[float(v) for v in row] for row in reader]
    saved = previous["empty_repeat"]
    check = blank_residual(rows, saved["rms_limit_N"], saved["peak_limit_N"])
    ensure(check == saved and check["passed"], "Dynamic blank exceeds its declared limits or differs from receipt")
    return dict(alignment_sha256=file_id(folder/"alignment.json"), raw_sha256=previous["raw_sha256"],
                bilateral_sha256=previous["bilateral_sha256"], **check)


def align(loaded, empty, loaded_poses, empty_poses, out, max_m, max_deg, *,
          loaded_pose_events=None, unloaded_pose_events=None, max_clock_residual_s=None, max_clock_drift_ppm=None,
          blank_limits=None, blank_check=None, marker_survey=None):
    ensure(not (blank_limits and blank_check), "Choose either checking a blank or applying one")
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
    survey = read_marker_survey(marker_survey) if marker_survey else None
    body_names = [mount[0] for mount in survey[2]] if survey else SIDES
    tracking = [f"{name}_tracked" for name in body_names] if survey else []
    pose_cols = [f"{s}_{key}" for s in body_names for key in ("x_m","y_m","z_m","qx","qy","qz","qw")]
    force_series = []
    for d, receipt in zip(dirs, receipts):
        period = receipt["time_resolution_s"]
        ensure(math.isfinite(period) and 0 < period <= .0005, "Invalid decoded force sampling period")
        force_series.append(table(d/"sensor-forces.csv", force_cols, max_gap_s=1.01*period))
    (lt, lf), (et, ef) = force_series
    event_paths = (loaded_pose_events, unloaded_pose_events)
    if any(event_paths):
        ensure(max_clock_residual_s is not None and math.isfinite(max_clock_residual_s)
               and 0 < max_clock_residual_s <= .0025,
               "Choose a positive maximum clock residual up to half a physics interval (0.0025 s)")
        ensure(max_clock_drift_ppm is not None and math.isfinite(max_clock_drift_ppm)
               and 0 < max_clock_drift_ppm < 1e6, "Choose a positive clock drift limit below 1000000 ppm")
    else:
        ensure(max_clock_residual_s is None and max_clock_drift_ppm is None,
               "Clock limits require controller acknowledgement files")
    clocks = [fit_pose_clock(events, d/"control-events.csv", max_clock_residual_s, max_clock_drift_ppm)
              if events else None for events, d in zip(event_paths, dirs)]
    poses = [table(p, pose_cols, clock, tracking_columns=tracking) for p, clock in zip((loaded_poses, empty_poses), clocks)]
    times = [0.0, *(t for t in lt if 0<t<7), 7.0]
    result = []
    max_pos = max_angle = 0.
    for t in times:
        il, wl = bracket(lt,t)
        ie, we = bracket(et,t)
        l, e = mix(lf[il],lf[il+1],wl), mix(ef[ie],ef[ie+1],we)
        row = [t]
        for j in range(2):
            a,q = measured_pad(poses[0],t,j,survey)
            b,other = measured_pad(poses[1],t,j,survey)
            pos = math.dist(a,b)
            cosine = abs(sum(x*y for x,y in zip(q,other)))
            angle = math.degrees(2*math.acos(min(1,cosine)))
            max_pos, max_angle = max(max_pos,pos), max(max_angle,angle)
            ensure(pos<=max_m and angle<=max_deg, "Unloaded baseline departed from measured pad path")
            row.extend(a)
            row.extend(rotate(q,[l[k]-e[k] for k in range(3*j,3*j+3)]))
        result.append(row)
    evidence=dict(source=[r["source"] for r in receipts],raw_sha256=[r["raw_sha256"] for r in receipts],
                  poses_sha256=list(map(file_id,(loaded_poses,empty_poses))),rig_sha256=receipts[0]["rig_sha256"],
                  pose_clocks={k: c or {"mode": "supplied_in_daq_time"} for k, c in zip(("loaded", "unloaded"), clocks)},
                  pose_limits=[max_m,max_deg],worst_baseline_position_m=max_pos,worst_baseline_angle_deg=max_angle)
    if marker_survey:
        evidence["marker_survey_sha256"] = file_id(marker_survey)
    if blank_limits or blank_check:
        ensure(len(set(evidence["source"])) == 1 and evidence["source"][0] in ("NI-DAQmx","synthetic_fixture"),
               "Blank requires matching physical or explicitly synthetic captures")
        if evidence["source"][0] == "NI-DAQmx":
            serial = receipts[0].get("device_serial")
            ensure(serial and serial == receipts[1].get("device_serial"),
                   "Decode both original captures with their acquisition device serial")
            evidence["device_serial"] = serial
    if blank_limits:
        evidence["empty_repeat"] = blank_residual(result, *blank_limits)
    if blank_check:
        evidence["verified_empty_repeat"] = verify_blank(blank_check, evidence)
    out.mkdir(exist_ok=False, parents=True)
    with (out/"bilateral.csv").open("x",newline="") as f:
        w=csv.writer(f)
        w.writerow(["t_s", *(f"{s}_{a}_{unit}" for s in SIDES for unit in ("m","N") for a in "xyz")])
        w.writerows(result)
    (out/"control-events.csv").write_bytes((loaded/"control-events.csv").read_bytes())
    evidence.update(bilateral_sha256=file_id(out/"bilateral.csv"), control_events_sha256=file_id(out/"control-events.csv"))
    (out/"alignment.json").write_text(json.dumps(evidence,indent=2)+"\n")
    return evidence


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("loaded", "unloaded", "loaded_poses", "unloaded_poses", "output"):
        p.add_argument(key,type=Path)
    p.add_argument("--max-baseline-position-m",required=True,type=float)
    p.add_argument("--max-baseline-angle-deg",required=True,type=float)
    p.add_argument("--loaded-pose-events", type=Path, help="350 indexed control acknowledgements on the loaded pose clock")
    p.add_argument("--unloaded-pose-events", type=Path, help="350 indexed control acknowledgements on the unloaded pose clock")
    p.add_argument("--max-clock-residual-s", type=float, help="Maximum allowed event timing error in seconds")
    p.add_argument("--max-clock-drift-ppm", type=float, help="Maximum allowed absolute clock rate correction in ppm")
    p.add_argument("--marker-survey", type=Path, help="Resolve two optically tracked rigid bodies into pad centres and sensor axes")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--empty-repeat-limits", type=float, nargs=2, metavar=("RMS_N","PEAK_N"),
                       help="Use a second empty run as the first input and evaluate the dynamic blank")
    group.add_argument("--checked-empty-repeat", type=Path, help="Verify a completed blank against this fold's baseline")
    a=p.parse_args()
    result = align(a.loaded,a.unloaded,a.loaded_poses,a.unloaded_poses,a.output,
                           a.max_baseline_position_m,a.max_baseline_angle_deg,
                           loaded_pose_events=a.loaded_pose_events, unloaded_pose_events=a.unloaded_pose_events,
                           max_clock_residual_s=a.max_clock_residual_s, max_clock_drift_ppm=a.max_clock_drift_ppm,
                           blank_limits=a.empty_repeat_limits, blank_check=a.checked_empty_repeat, marker_survey=a.marker_survey)
    print(json.dumps(result))
    if "empty_repeat" in result and not result["empty_repeat"]["passed"]:
        raise SystemExit(1)
