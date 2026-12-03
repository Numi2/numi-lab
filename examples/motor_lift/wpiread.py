import struct, sys


def entries(file):
    b = open(file, "rb").read()
    assert b[:6] == b"WPILOG"
    i = 12 + int.from_bytes(b[8:12], "little")
    names = {}

    def uint(buf):
        return int.from_bytes(buf, "little")

    while i < len(b):
        hdr = b[i]
        i += 1
        a = 1 + (hdr & 3)
        n = 1 + ((hdr >> 2) & 3)
        t = 1 + ((hdr >> 4) & 7)
        eid = uint(b[i : i + a])
        size = uint(b[i + a : i + a + n])
        stamp = uint(b[i + a + n : i + a + n + t]) * 1e-6
        i += a + n + t
        data = b[i : i + size]
        i += size
        if eid == 0:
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
