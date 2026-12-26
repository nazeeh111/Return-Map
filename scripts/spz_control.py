"""Optional external storage control using Niantic's reference SPZ codec.

Only the benchmark programs call this bridge, with a locally built library explicitly
selected by the operator. Never infer a library path from a map or report.
"""

import ctypes as ffi
import hashlib
import struct
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

from returnmap.model import MIB, SPLAT


class SpzControl:
    application_id = 0x5253505A  # RSPZ. Incompatible with an ordinary .rmap.
    upstream_revision = "2613c8db96cd766349c82295b6cc93b64930ff6e"

    def __init__(self, path):
        if not path:
            raise ValueError("pass --spz-lib pointing to your locally built SPZ bridge")
        if sys.byteorder != "little" or SPLAT.itemsize != 22:
            raise ValueError("SPZ benchmark requires the little-endian full-precision layout")
        library = Path(path).resolve(strict=True)
        self.digest = hashlib.sha256(library.read_bytes()).hexdigest()
        self.native = ffi.CDLL(str(library))
        for method in (self.native.encode_page, self.native.decode_page):
            method.argtypes = [ffi.c_void_p, ffi.c_size_t, ffi.c_void_p, ffi.c_size_t]
            method.restype = ffi.c_size_t
        self.reads = self.writes = self.stored = self.source = 0
        self.decoding_ms = self.encoding_ms = 0.0

    def reserve(self, cfg):
        if cfg.splat_dtype != SPLAT:
            raise ValueError("SPZ requires full-precision resident pages")
        # Native vectors, compression buffers, lossless side stream and Python copies.
        return 2 * MIB + cfg.splats * 512

    def encode(self, data):
        if not len(data):
            return b""
        start = perf_counter()
        points = np.ascontiguousarray(data)
        if points.ndim != 1 or points.dtype != SPLAT:
            raise ValueError("unsupported SPZ input")
        count = len(points)
        buf = ffi.create_string_buffer(32 * count + 4096)
        size = self.native.encode_page(points.ctypes.data, count, buf, len(buf))
        if not 0 < size <= len(buf):
            raise ValueError("SPZ could not encode geometry within the storage control limits")
        evidence = points.view(np.uint8).reshape(count, 22)[:, 20:]
        blob = struct.pack("<I", count) + evidence.tobytes() + buf[:size]
        self.writes += 1
        self.source += points.nbytes
        self.stored += len(blob)
        self.encoding_ms += (perf_counter() - start) * 1000
        return blob

    def decode(self, blob, limit):
        if not blob:
            return b""
        start = perf_counter()
        if len(blob) < 4:
            raise ValueError("missing SPZ page header")
        n = struct.unpack_from("<I", blob)[0]
        offset = 4 + 2 * n
        if not 0 < n <= limit or not offset < len(blob) <= offset + 32 * n + 4096:
            raise ValueError("SPZ page exceeds allocation")
        data = blob[offset:]
        result = np.empty(n, SPLAT)
        if self.native.decode_page(data, len(data), result.ctypes.data, n) != n:
            raise ValueError("could not decode trusted SPZ page")
        result.view(np.uint8).reshape(n, 22)[:, 20:] = np.frombuffer(blob[4:offset], "u1").reshape(
            n, 2
        )
        self.reads += 1
        raw = result.tobytes()
        self.decoding_ms += (perf_counter() - start) * 1000
        return raw

    def report(self):
        return {
            "pinned_source": self.upstream_revision,
            "library_sha256": self.digest,
            "writes": self.writes,
            "reads": self.reads,
            "input_bytes_written": self.source,
            "encoded_bytes_written": self.stored,
            "encode_ms": self.encoding_ms,
            "decode_ms": self.decoding_ms,
        }
