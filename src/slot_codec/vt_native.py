"""Optional native Apple Silicon VideoToolbox backend via ctypes.

Compiles `native/_vt_native.mm` lazily into `native/libslot_vt.dylib` on macOS
if not already built, eliminating ffmpeg subprocess startup, OS pipe copies, and
50% wasted neutral UV chroma bytes while producing/decoding 100% standard Annex-B
HEVC Main10 bitstreams.
"""

from __future__ import annotations

import ctypes
import platform
import shutil
import subprocess
from pathlib import Path

import numpy as np

_NATIVE_DIR = Path(__file__).resolve().parent / "native"
_SRC_PATH = _NATIVE_DIR / "_vt_native.mm"
_DYLIB_PATH = _NATIVE_DIR / "libslot_vt.dylib"

_LIB_CACHE: ctypes.CDLL | None = None
_LIB_CHECKED: bool = False


def build_native_videotoolbox(*, force: bool = False) -> Path | None:
    """Compile `_vt_native.mm` -> `libslot_vt.dylib` on macOS if Xcode/clang++ is available."""
    if platform.system() != "Darwin" or not _SRC_PATH.exists():
        return None
    if _DYLIB_PATH.exists() and not force and _DYLIB_PATH.stat().st_mtime >= _SRC_PATH.stat().st_mtime:
        return _DYLIB_PATH

    cxx = shutil.which("clang++")
    if cxx is None:
        return None

    cmd = [
        cxx,
        "-std=c++20",
        "-O3",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-fobjc-arc",
        "-shared",
        "-fPIC",
        str(_SRC_PATH),
        "-framework",
        "Foundation",
        "-framework",
        "VideoToolbox",
        "-framework",
        "CoreMedia",
        "-framework",
        "CoreVideo",
        "-o",
        str(_DYLIB_PATH),
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    if res.returncode != 0 or not _DYLIB_PATH.exists():
        return None
    return _DYLIB_PATH


def _load_lib() -> ctypes.CDLL | None:
    global _LIB_CACHE, _LIB_CHECKED
    if _LIB_CHECKED:
        return _LIB_CACHE
    _LIB_CHECKED = True
    dylib = build_native_videotoolbox()
    if dylib is None:
        return None
    try:
        lib = ctypes.CDLL(str(dylib))
        lib.slot_vt_encode_y10.argtypes = [
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_size_t),
        ]
        lib.slot_vt_encode_y10.restype = ctypes.c_int

        lib.slot_vt_decode_y10.argtypes = [
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_size_t,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.POINTER(ctypes.c_uint32),
        ]
        lib.slot_vt_decode_y10.restype = ctypes.c_int

        lib.slot_vt_free.argtypes = [ctypes.c_void_p]
        lib.slot_vt_free.restype = None
        _LIB_CACHE = lib
    except OSError:
        _LIB_CACHE = None
    return _LIB_CACHE


def native_videotoolbox_available() -> bool:
    return _load_lib() is not None


def vt_encode_y10(
    y_frames: np.ndarray,
    *,
    quality: int,
    keyframe_flags: np.ndarray | None = None,
) -> bytes:
    """Encode `(N, H, W)` uint16 [0..1023] luma frames to standard Annex-B HEVC Main10."""
    lib = _load_lib()
    if lib is None:
        raise RuntimeError("Native VideoToolbox library is not available")
    arr = np.ascontiguousarray(y_frames, dtype="<u2")
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D (N, H, W) array, got {arr.shape}")
    n_frames, height, width = arr.shape
    kf_ptr = None
    kf_arr = None
    if keyframe_flags is not None:
        kf_arr = np.ascontiguousarray(keyframe_flags, dtype=np.uint8)
        if kf_arr.shape != (n_frames,):
            raise ValueError(f"keyframe_flags shape {kf_arr.shape} != ({n_frames},)")
        kf_ptr = kf_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))

    out_ptr = ctypes.c_void_p()
    out_len = ctypes.c_size_t()
    q_norm = max(0.05, min(1.0, float(quality) / 100.0))
    rc = lib.slot_vt_encode_y10(
        arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        n_frames,
        width,
        height,
        ctypes.c_float(q_norm),
        kf_ptr,
        ctypes.byref(out_ptr),
        ctypes.byref(out_len),
    )
    if rc != 0:
        raise RuntimeError(f"Native VideoToolbox encode failed (status={rc})")
    try:
        return ctypes.string_at(out_ptr.value, out_len.value)
    finally:
        lib.slot_vt_free(out_ptr)


def vt_decode_y10(annexb: bytes, *, expected_frames: int, width: int, height: int) -> np.ndarray:
    """Decode standard Annex-B HEVC Main10 bitstream directly into `(N, H, W)` uint16 [0..1023]."""
    lib = _load_lib()
    if lib is None:
        raise RuntimeError("Native VideoToolbox library is not available")
    src = np.frombuffer(annexb, dtype=np.uint8)
    out = np.empty((expected_frames, height, width), dtype="<u2")
    decoded = ctypes.c_uint32(0)
    rc = lib.slot_vt_decode_y10(
        src.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        len(annexb),
        expected_frames,
        width,
        height,
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        ctypes.byref(decoded),
    )
    if rc != 0 or decoded.value != expected_frames:
        raise RuntimeError(
            f"Native VideoToolbox decode failed (status={rc}, decoded={decoded.value}/{expected_frames})"
        )
    return out
