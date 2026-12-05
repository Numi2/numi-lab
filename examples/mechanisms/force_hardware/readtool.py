"""Read the numeric graphics arrays embedded in the published MATLAB FIG files."""

import io
from scipy.io import loadmat
from scipy.io.matlab._mio5 import MatFile5Reader


def arrays(path):
    v = loadmat(path, struct_as_record=False, squeeze_me=True)
    f = io.BytesIO(v["__function_workspace__"].tobytes())
    f.seek(8)
    reader = MatFile5Reader(f, struct_as_record=False, squeeze_me=True, byte_order="<")
    reader.initialize_read()
    h, n = reader.read_var_header()
    o = reader.read_var_array(h).MCOS[0]["_ObjectMetadata"]
    return o
