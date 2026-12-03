"""Fetch and hash the five real recordings used by the Mac lift qualification."""

import hashlib
from pathlib import Path
import sys
import urllib.request

root = Path(sys.argv[1])
root.mkdir(parents=True, exist_ok=True)
warp = "https://raw.githubusercontent.com/Team865/FRC-2025/64d61aee12963a141f911cd41acff68fecbf4030/logs/dcmp/"
urls = {
    "elevator_sysid.wpilog": "https://raw.githubusercontent.com/RustBeltRobotics/2025Reefscape/212116d03619a3e50f11f858f4e965dc0f1ef9a8/elevator_sysid.wpilog",
    "team865.wpilog": warp + "akit_25-04-02_18-29-01_oncmp1_p2.wpilog",
    "team865-q2.wpilog": warp + "akit_25-04-03_09-18-42_oncmp1_q2.wpilog",
    "team865-q12.wpilog": warp + "akit_25-04-03_10-57-02_oncmp1_q12.wpilog",
    "team865-q19.wpilog": warp + "akit_25-04-03_12-01-35_oncmp1_q19.wpilog",
}
for line in Path(__file__).with_name("recordings.sha256").read_text().splitlines():
    digest, name = line.split()
    file = root / name
    if not file.exists():
        temp = file.with_suffix(".partial")
        urllib.request.urlretrieve(urls[name], temp)
        if hashlib.sha256(temp.read_bytes()).hexdigest() != digest:
            raise ValueError(name)
        temp.replace(file)
    if hashlib.sha256(file.read_bytes()).hexdigest() != digest:
        raise ValueError(name)
