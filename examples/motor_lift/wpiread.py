import sys
import warnings
from pathlib import Path


def entries(file, *, allow_partial_tail=False):
    b = Path(file).read_bytes()
    if len(b) < 12 or b[:6] != b"WPILOG":
        raise ValueError("Invalid WPILog header")

    def partial(start):
        message = f"Incomplete final WPILog record at byte {start} of {len(b)}"
        if not allow_partial_tail:
            raise ValueError(message)
        warnings.warn(message, RuntimeWarning)
    i = 12 + int.from_bytes(b[8:12], "little")
    names = {}

    def uint(buf):
        return int.from_bytes(buf, "little")

    while i < len(b):
        start = i
        hdr = b[i]
        i += 1
        a = 1 + (hdr & 3)
        n = 1 + ((hdr >> 2) & 3)
        t = 1 + ((hdr >> 4) & 7)
        if i + a + n + t > len(b):
            partial(start)
            return
        eid = uint(b[i : i + a])
        size = uint(b[i + a : i + a + n])
        stamp = uint(b[i + a + n : i + a + n + t]) * 1e-6
        i += a + n + t
        if i + size > len(b):
            partial(start)
            return
        data = b[i : i + size]
        i += size
        if eid == 0:
            if not data:
                raise ValueError(f"Empty WPILog control record at byte {start}")
            if data[0] == 0:
                off = 5
                fld = []
                for _ in range(3):
                    sz = uint(data[off : off + 4])
                    off += 4
                    fld.append(data[off : off + sz].decode())
                    off += sz
                names[uint(data[1:5])] = fld
                yield None, stamp, fld
        elif eid in names:
            yield names[eid], stamp, data


if __name__ == "__main__":
    for key, t, value in entries(sys.argv[1]):
        if key is None and any(
            k in value[0].lower()
            for k in (
                "elev",
                "position",
                "velocity",
                "temp",
                "current",
                "voltage",
                "sysid",
                "motor",
            )
        ):
            print(value[:2])
