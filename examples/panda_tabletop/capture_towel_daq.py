"""Capture simultaneously sampled Panda fingertip bridges and the controller's acknowledgement line."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

SIDES = ("left", "right")
BRIDGES = [f"{s}_g{i}_V" for s in SIDES for i in range(6)]
FIELDS = ["sample", *BRIDGES, "ack_V"]


def ensure(condition, message):
    if not condition:
        raise ValueError(message)


def file_id(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_config(path):
    config = json.loads(path.read_text())
    channels = [config[s]["channels"] for s in SIDES]
    ensure(all(len(c) == 6 for c in channels), "Each fingertip needs six conditioned bridge voltages")
    names = [*channels[0], *channels[1], config["ack_channel"]]
    ensure(all(isinstance(c, str) and c.startswith(config["device"] + "/ai")
               and c.split("/ai")[-1].isdigit() for c in names) and len(set(names)) == 13,
           "Use thirteen distinct analog input channels on one device")
    ensure(all(isinstance(config[s]["serial"], str) and config[s]["serial"].strip()
               and isinstance(config[s]["calibration_id"], str) and config[s]["calibration_id"].strip()
               for s in SIDES) and config["left"]["serial"] != config["right"]["serial"],
           "Identify both independent sensors and calibrations")
    for s in SIDES:
        m = config[s]["force_N_per_V"]
        ensure(len(m) == 3 and all(len(row) == 6 and all(math.isfinite(x) for x in row) for row in m),
               "Expected three force rows from the serial-specific calibration in N/V")
        basis = []
        for row in m:
            scale = math.hypot(*row)
            ensure(scale > 0, "Calibration must resolve three independent force axes")
            v = [x / scale for x in row]
            for axis in basis:
                projection = sum(x * y for x, y in zip(v, axis))
                v = [x - projection * y for x, y in zip(v, axis)]
            size = math.hypot(*v)
            ensure(size > 1e-8, "Calibration must resolve three independent force axes")
            basis.append([x / size for x in v])
        rails = config[s].get("bridge_limit_V", [9.99] * 6)
        ensure(len(rails) == 6 and all(math.isfinite(v) and 0 < v <= 9.99 for v in rails),
               "Specify six positive conditioned bridge limits within the ADC range")
        ensure(config[s]["force_sign"] in (-1, 1), "Declare the sign of force on the jaw")
    return config, names


def record(config_path, output):
    import nidaqmx
    import numpy as np
    from nidaqmx.constants import AcquisitionType, Edge, TerminalConfiguration, TaskMode
    from nidaqmx.stream_readers import AnalogMultiChannelReader
    from nidaqmx.system.device import Device
    config, channels = read_config(config_path)
    device = Device(config["device"])
    ensure(device.ai_simultaneous_sampling_supported and not device.dev_is_simulated,
           "A physical simultaneous-sampling DAQ is required")
    rate = float(config["rate_Hz"])
    ensure(math.isfinite(rate) and 2000 <= rate <= 20000, "Select 2 to 20 kHz")
    ensure(config["start_trigger"].startswith("/" + config["device"] + "/PFI"),
           "Use a hardware arm trigger on the sampling device")
    output.mkdir(exist_ok=False, parents=True)
    (output / "rig.json").write_bytes(config_path.read_bytes())
    count = math.ceil(rate * 8)
    data = np.empty((len(channels), count), dtype=np.float64)
    with nidaqmx.Task() as task:
        for name in channels:
            task.ai_channels.add_ai_voltage_chan(name, terminal_config=TerminalConfiguration.DIFF,
                                                 min_val=-10, max_val=10)
        task.timing.cfg_samp_clk_timing(rate, sample_mode=AcquisitionType.FINITE, samps_per_chan=count)
        task.triggers.start_trigger.cfg_dig_edge_start_trig(config["start_trigger"], trigger_edge=Edge.RISING)
        task.control(TaskMode.TASK_COMMIT)
        actual_rate = task.timing.samp_clk_rate
        reader = AnalogMultiChannelReader(task.in_stream)
        task.start()
        print("Waiting for acquisition arm pulse", flush=True)
        received = reader.read_many_sample(data, number_of_samples_per_channel=count, timeout=90)
        ensure(received == count, "Incomplete physical acquisition")
    path = output / "bridge.csv"
    with path.open("x", newline="") as f:
        w = csv.writer(f)
        w.writerow(FIELDS)
        for i, sample in enumerate(data.T):
            w.writerow((i, *sample))
    receipt = dict(source="NI-DAQmx", device_serial=device.dev_serial_num, device_model=device.product_type,
                   rate_Hz=actual_rate, samples=count, rig_sha256=file_id(output / "rig.json"),
                   bridge_sha256=file_id(path))
    (output / "capture.json").write_text(json.dumps(receipt, indent=2) + "\n")


def bridge_samples(raw, config):
    with raw.open(newline="") as f:
        rows = csv.DictReader(f)
        ensure(rows.fieldnames == FIELDS, "Unexpected DAQ channel order")
        for i, row in enumerate(rows):
            ensure(int(row["sample"]) == i, "Missing ADC sample")
            values = [float(row[k]) for k in FIELDS[1:]]
            ensure(all(math.isfinite(v) and abs(v) < 9.99 for v in values), "Clipped or invalid voltage")
            forces = []
            for j, side in enumerate(SIDES):
                gauges = values[j*6:j*6+6]
                limits = config[side].get("bridge_limit_V", [9.99] * 6)
                ensure(all(abs(v) < rail for v, rail in zip(gauges, limits)), "Conditioner channel saturated")
                forces.extend(config[side]["force_sign"] * sum(a*b for a, b in zip(row, gauges))
                              for row in config[side]["force_N_per_V"])
            yield i, values[-1], forces


def decode(directory, destination):
    config, _ = read_config(directory / "rig.json")
    receipt = json.loads((directory / "capture.json").read_text())
    raw = directory / "bridge.csv"
    ensure(file_id(raw) == receipt["bridge_sha256"] and file_id(directory / "rig.json") == receipt["rig_sha256"],
           "Capture or rig configuration changed")
    rate = float(receipt["rate_Hz"])
    ensure(math.isfinite(rate) and rate >= 2000, "Insufficient time resolution")
    edges, loads = [], []
    high = False
    for i, ack, forces in bridge_samples(raw, config):
        if i == 0:
            ensure(ack <= 0.8, "Acknowledgement line must start low")
        if not high and ack >= 2.0:
            edges.append(i)
            high = True
        elif high and ack <= 0.8:
            high = False
        loads.append(forces)
    ensure(len(loads) == receipt["samples"] and len(edges) == 350, "Expected a complete trial with 350 acknowledgements")
    ensure(edges[0]/rate >= 0.05 and (len(loads)-1-edges[0])/rate >= 7.0,
           "Capture needs a pre-trigger baseline and the complete fold")
    times = [(i-edges[0])/rate for i in edges]
    ensure(all(abs(t-i*0.02) <= 0.0025 for i,t in enumerate(times)), "Controller timing differs from reference")
    destination.mkdir(parents=True, exist_ok=False)
    with (destination / "control-events.csv").open("x", newline="") as f:
        w = csv.writer(f)
        w.writerow(("index", "t_s"))
        w.writerows(enumerate(times))
    with (destination / "sensor-forces.csv").open("x", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_s", *(f"{s}_{a}_N" for s in SIDES for a in "xyz")])
        w.writerows(((i-edges[0])/rate, *values) for i, values in enumerate(loads))
    result = dict(source=receipt["source"], samples=len(loads), controls=len(edges), trigger_s=0,
                  trigger_sample=edges[0], time_resolution_s=1/rate, frame="sensor",
                  force_includes_fixture_and_bias=True, raw_sha256=receipt["bridge_sha256"],
                  rig_sha256=receipt["rig_sha256"],force_sha256=file_id(destination/"sensor-forces.csv"),
                  events_sha256=file_id(destination/"control-events.csv"))
    if "device_serial" in receipt:
        result["device_serial"] = receipt["device_serial"]
    (destination / "decoded.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="operation", required=True)
    for name, source in (("record","rig"), ("decode","capture")):
        cmd = commands.add_parser(name)
        cmd.add_argument(source, type=Path)
        cmd.add_argument("destination", type=Path)
    args = p.parse_args()
    if args.operation == "record":
        record(args.rig, args.destination)
    else:
        print(json.dumps(decode(args.capture, args.destination)))


if __name__ == "__main__":
    main()
