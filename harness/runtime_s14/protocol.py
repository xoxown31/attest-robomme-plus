"""Length-prefixed message: 4-byte big-endian header length, JSON header, then raw array bytes.
Header: {"op": ..., ..., "arrays": [{"name", "dtype", "shape"}]}. No pickle anywhere."""
import json
import struct

import numpy as np

DTYPES = {"uint8", "int16", "int32", "float32", "float64", "bool"}
MAX_HEADER = 1 << 20
MAX_ARRAY = 1 << 30


def write_msg(f, header, arrays=None):
    arrays = arrays or {}
    specs, blobs = [], []
    for k, a in arrays.items():
        a = np.ascontiguousarray(a)
        if str(a.dtype) not in DTYPES:
            raise ValueError(f"dtype {a.dtype} not allowed")
        specs.append({"name": k, "dtype": str(a.dtype), "shape": list(a.shape)}); blobs.append(a.tobytes())
    h = json.dumps({**header, "arrays": specs}).encode()
    f.write(struct.pack(">I", len(h))); f.write(h)
    for b in blobs:
        f.write(b)
    f.flush()


def _read_exact(f, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = f.read(n - len(buf))
        if not chunk:
            raise EOFError
        buf += chunk
    return bytes(buf)


def read_msg(f, allow_arrays=True):
    (n,) = struct.unpack(">I", _read_exact(f, 4))
    if n > MAX_HEADER:
        raise ValueError("header too large")
    h = json.loads(_read_exact(f, n).decode())
    if not isinstance(h, dict):
        raise ValueError("header must be an object")
    arrays = {}
    for s in h.pop("arrays", []):
        if not allow_arrays:
            raise ValueError("arrays not accepted on this channel")
        if s["dtype"] not in DTYPES:
            raise ValueError("bad dtype")
        shape = [int(x) for x in s["shape"]]
        nb = int(np.prod(shape)) * np.dtype(s["dtype"]).itemsize
        if nb > MAX_ARRAY:
            raise ValueError("array too large")
        arrays[str(s["name"])] = np.frombuffer(_read_exact(f, nb), dtype=s["dtype"]).reshape(shape)
    return h, arrays
