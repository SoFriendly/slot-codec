"""slot-codec: Hardware 10-bit HEVC and quantization codecs for llama.cpp KV slot state files."""

from .codecs import (
    PRESETS,
    auto_decode_slot,
    available_backends,
    decode_hevc10,
    decode_progressive,
    decode_slot,
    detect_hevc_backend,
    encode_hevc10,
    encode_progressive,
    encode_slot,
    hevc_nvenc_available,
    hevc_videotoolbox_available,
    inspect_container,
    zstd_available,
)
from .slot_format import KVBlock, ParsedSlot, format_report, make_synthetic_slot, parse_slot

__all__ = [
    "KVBlock",
    "PRESETS",
    "ParsedSlot",
    "auto_decode_slot",
    "available_backends",
    "decode_hevc10",
    "decode_progressive",
    "decode_slot",
    "detect_hevc_backend",
    "encode_hevc10",
    "encode_progressive",
    "encode_slot",
    "format_report",
    "hevc_nvenc_available",
    "hevc_videotoolbox_available",
    "inspect_container",
    "make_synthetic_slot",
    "parse_slot",
    "zstd_available",
]
