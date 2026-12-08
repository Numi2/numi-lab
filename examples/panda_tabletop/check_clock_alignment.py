"""Check edge timing on one common-clock capture from a bench pulse test."""
import argparse
import csv
import hashlib
import json
import math
from decimal import Decimal, InvalidOperation
from pathlib import Path
import sys

CHANNELS = ("trigger_V", "left_V", "right_V")
PAIRS = (("trigger_V", "left_V"), ("trigger_V", "right_V"), ("left_V", "right_V"))

def check(path, thresholds, expected, budget_us):
    if (not isinstance(thresholds, (tuple, list)) or type(expected) is not int or expected < 1 or type(budget_us) not in (float, int)
            or not math.isfinite(budget_us) or budget_us <= 0 or len(thresholds) != 3
            or not all(type(v) in (float, int) and math.isfinite(v) for v in thresholds)):
        raise ValueError("Choose a positive edge count and timing budget, and three finite voltage thresholds.")
    edges = {name: [] for name in CHANNELS}
    previous = None
    sample_count = 0
    max_period = Decimal(0)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        def lines():
            for raw in stream:
                digest.update(raw)
                yield raw.decode("utf-8-sig")
        reader = csv.DictReader(lines())
        if not reader.fieldnames or any(reader.fieldnames.count(key) != 1 for key in ("t_s", *CHANNELS)):
            raise ValueError("Expected t_s, trigger_V, left_V and right_V.")
        for row in reader:
            try:
                time = Decimal(row["t_s"])
            except InvalidOperation as error:
                raise ValueError("Invalid timestamp.") from error
            volts = [float(row[name]) for name in CHANNELS]
            if not time.is_finite() or not all(map(math.isfinite, volts)):
                raise ValueError("Non-finite time or voltage.")
            states = [v >= threshold for v, threshold in zip(volts, thresholds)]
            if previous is None:
                if any(states):
                    raise ValueError("Start with every channel below its threshold.")
            else:
                last, before = previous
                if time <= last:
                    raise ValueError("Timestamps must increase strictly.")
                max_period = max(max_period, time - last)
                for name, old, new in zip(CHANNELS, before, states):
                    if old != new:
                        if len(edges[name]) >= 2 * expected:
                            raise ValueError("More pulse edges than declared on " + name)
                        edges[name].append((new, last, time))
            previous = time, states
            sample_count += 1
    if not previous or any(previous[1]) or any(len(v) != 2 * expected for v in edges.values()):
        raise ValueError("Expected every declared pulse to rise and fall on all three channels, ending low.")
    results = {}
    for first, second in PAIRS:
        worst = None
        for index, (a, b) in enumerate(zip(edges[first], edges[second])):
            if a[0] != b[0]:
                raise ValueError("Edge polarity or order differs.")
            # A crossing can be anywhere between adjacent samples.
            low = float((b[1] - a[2]) * 1_000_000)
            high = float((b[2] - a[1]) * 1_000_000)
            upper = max(abs(low), abs(high))
            if worst is None or upper > worst["maxAbsSkewUs"]:
                worst = dict(pulse=index // 2 + 1, edge="rising" if a[0] else "falling",
                             firstBracketS=[float(a[1]), float(a[2])], secondBracketS=[float(b[1]), float(b[2])],
                             signedSkewIntervalUs=[low, high], maxAbsSkewUs=upper)
        results[first + " to " + second] = worst
    max_gap_us = float(max_period * 1_000_000)
    passed = max_gap_us <= budget_us and all(r["maxAbsSkewUs"] <= budget_us for r in results.values())
    return dict(inputSHA256=digest.hexdigest(), samples=sample_count, pulseCount=expected,
                budgetUs=budget_us, largestSampleGapUs=max_gap_us, thresholdsV=dict(zip(CHANNELS, thresholds)),
                comparisons=results, withinBudget=passed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--pulses", type=int, required=True)
    parser.add_argument("--thresholds-v", type=float, nargs=3, metavar=("TRIGGER", "LEFT", "RIGHT"), required=True)
    parser.add_argument("--budget-us", type=float, required=True)
    args = parser.parse_args()
    try:
        result = check(args.capture, args.thresholds_v, args.pulses, args.budget_us)
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.exit(2, str(error) + "\n")
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result["withinBudget"] else 1

if __name__ == "__main__":
    sys.exit(main())
