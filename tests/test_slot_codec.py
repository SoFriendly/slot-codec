import hashlib
import tempfile
import unittest
from pathlib import Path

from slot_codec.bench import measure_kv_fidelity
from slot_codec.cli import main as cli_main
from slot_codec.codecs import (
    PRESETS,
    _choose_hevc_frame_dims,
    _hevc_decode_cmd,
    _hevc_encode_cmd,
    auto_decode_slot,
    available_backends,
    decode_hevc10,
    decode_progressive,
    decode_slot,
    encode_hevc10,
    encode_slot,
    hevc_videotoolbox_available,
    inspect_container,
    zstd_available,
)
from slot_codec.vt_native import native_videotoolbox_available
from slot_codec.slot_format import make_synthetic_slot, parse_slot


class SlotCodecTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        # Compact synthetic llama.cpp slot file (~2.5 MB) for fast unit tests
        cls.blob = make_synthetic_slot(
            n_tokens=256,
            n_layers=4,
            n_embd_kv=256,
            recurrent_tail_bytes=128 * 1024,
            seed=7,
        )
        cls.parsed = parse_slot(cls.blob)

    def test_parse_and_splice_are_bit_exact(self):
        self.assertEqual(self.parsed.n_tokens, 256)
        self.assertEqual(self.parsed.n_streams, 1)
        self.assertEqual(len(self.parsed.f16_kv_blocks), 8)  # 4 K + 4 V
        self.assertEqual(self.parsed.tail_bytes, 128 * 1024)
        rebuilt = self.parsed.splice(self.blob, {})
        self.assertEqual(
            hashlib.sha256(self.blob).hexdigest(),
            hashlib.sha256(rebuilt).hexdigest(),
        )

    @unittest.skipUnless(zstd_available(), "zstd CLI not installed")
    def test_zstd_and_bitplane_are_bit_exact(self):
        for codec in ("zstd", "bitplane-zstd"):
            enc = encode_slot(codec, self.blob, parsed=self.parsed)
            dec = decode_slot(codec, enc)
            self.assertEqual(dec, self.blob, f"{codec} round-trip was not bit-exact")

    @unittest.skipUnless(zstd_available(), "zstd CLI not installed")
    def test_q8_and_lut4_preserve_lossless_shell_and_high_cosine(self):
        for codec, min_cos in (
            ("q8-zstd", 0.999),
            ("q4-block32-zstd", 0.98),
            ("lut4-zstd", 0.99),
            ("lut4-modos", 0.99),
            ("lut4-errdiff", 0.99),
        ):
            enc = encode_slot(codec, self.blob, parsed=self.parsed)
            self.assertLess(len(enc), len(self.blob))
            dec = decode_slot(codec, enc)
            fid = measure_kv_fidelity(self.blob, dec, self.parsed)
            self.assertTrue(fid["shell_exact"])
            self.assertGreater(fid["mean_cosine"], min_cos)
            if codec in ("lut4-modos", "lut4-errdiff"):
                blk = self.parsed.f16_kv_blocks[0]
                a = blk.as_f16_array(self.blob)
                b = blk.as_f16_array(dec)
                self.assertEqual(a[:8].tobytes(), b[:8].tobytes())
                if codec == "lut4-modos":
                    self.assertEqual(a[-128:].tobytes(), b[-128:].tobytes())

    @unittest.skipUnless(zstd_available(), "zstd CLI not installed")
    def test_progressive_decodes_4bit_8bit_and_bit_exact_f16(self):
        enc = encode_slot("progressive", self.blob, parsed=self.parsed)
        for prec, min_cos in (("4bit", 0.99), ("8bit", 0.999), ("f16", 1.0)):
            dec = decode_progressive(enc, precision=prec)
            fid = measure_kv_fidelity(self.blob, dec, self.parsed)
            self.assertTrue(fid["shell_exact"])
            self.assertGreaterEqual(fid["mean_cosine"], min_cos)
            if prec == "f16":
                self.assertEqual(dec, self.blob)

    @unittest.skipUnless(
        zstd_available() and hevc_videotoolbox_available(),
        "ffmpeg with hevc_videotoolbox or zstd not available",
    )
    def test_hevc10_preserves_lossless_shell_and_high_cosine(self):
        try:
            enc = encode_slot("hevc10", self.blob, parsed=self.parsed, hevc_quality=85)
        except RuntimeError as exc:
            if "-12908" in str(exc) or "Cannot create compression session" in str(exc):
                self.skipTest("Hardware VideoToolbox session disallowed in this environment")
            raise
        self.assertLess(len(enc), len(self.blob))
        dec = decode_slot("hevc10", enc)
        fid = measure_kv_fidelity(self.blob, dec, self.parsed)
        self.assertTrue(fid["shell_exact"])
        self.assertGreater(fid["mean_cosine"], 0.99)
        # First 4 attention-sink tokens must be bit-exact F16
        blk = self.parsed.f16_kv_blocks[0]
        self.assertEqual(blk.as_f16_array(self.blob)[:4].tobytes(), blk.as_f16_array(dec)[:4].tobytes())
        info = inspect_container(enc)
        self.assertEqual(info["codec"], "hevc10")
        self.assertEqual(info["backend"], "videotoolbox")
        self.assertEqual(auto_decode_slot(enc), dec)

    def test_nvenc_and_cpu_command_builders(self):
        nv_enc = _hevc_encode_cmd(512, 512, 65, "nvenc")
        self.assertIn("hevc_nvenc", nv_enc)
        self.assertIn("main10", nv_enc)
        self.assertIn("constqp", nv_enc)
        self.assertIn("-qp", nv_enc)
        self.assertIn("-bf", nv_enc)
        self.assertIn("pc", nv_enc)
        nv_dec = _hevc_decode_cmd("nvenc")
        self.assertIn("cuda", nv_dec)
        self.assertIn("balanced", PRESETS)
        self.assertEqual(PRESETS["balanced"][:2], ("hevc10", 65))
        self.assertIsInstance(available_backends(), dict)
        # CTU-64 alignment + <=0.65 MPix sweet-spot frame budget
        w1, h1 = _choose_hevc_frame_dims(512, 4096, frame_h=512)
        self.assertEqual((w1, h1), (512, 512))
        w2, h2 = _choose_hevc_frame_dims(2048, 4096, frame_h=512)
        self.assertEqual(w2 % 64, 0)
        self.assertEqual(h2 % 64, 0)
        self.assertLessEqual(w2 * h2, 655360)

    @unittest.skipUnless(zstd_available(), "zstd CLI not installed")
    def test_crc32_detects_corrupt_archive(self):
        enc = bytearray(encode_slot("q4-block32-zstd", self.blob, parsed=self.parsed))
        enc[-1] ^= 0xFF
        with self.assertRaises(ValueError):
            decode_slot("q4-block32-zstd", bytes(enc))

    @unittest.skipUnless(
        zstd_available() and native_videotoolbox_available(),
        "Native VideoToolbox or zstd not available",
    )
    def test_native_vt_and_ffmpeg_interoperability(self):
        enc_native = encode_hevc10(self.blob, parsed=self.parsed, quality=75, backend="videotoolbox", use_native=True)
        dec_native = decode_hevc10(enc_native, backend="videotoolbox")
        fid = measure_kv_fidelity(self.blob, dec_native, self.parsed)
        self.assertTrue(fid["shell_exact"])
        self.assertGreater(fid["mean_cosine"], 0.99)
        # Verify standard Annex-B interoperability: native VT output decodes cleanly via ffmpeg CPU
        dec_cpu = decode_hevc10(enc_native, backend="cpu")
        fid_cpu = measure_kv_fidelity(self.blob, dec_cpu, self.parsed)
        self.assertTrue(fid_cpu["shell_exact"])
        self.assertGreater(fid_cpu["mean_cosine"], 0.99)

    @unittest.skipUnless(zstd_available(), "zstd CLI not installed")
    def test_cli_compress_inspect_decompress_and_watch(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            src = td_path / "chat.bin"
            ctxvid = td_path / "chat.ctxvid"
            restored = td_path / "chat_restored.bin"
            src.write_bytes(self.blob)

            self.assertEqual(cli_main(["backends", "--json"]), 0)
            self.assertEqual(cli_main(["compress", str(src), "-o", str(ctxvid), "--preset", "near-lossless"]), 0)
            self.assertTrue(ctxvid.exists())
            self.assertLess(ctxvid.stat().st_size, src.stat().st_size)
            self.assertEqual(cli_main(["inspect", str(ctxvid), "--json"]), 0)
            self.assertEqual(cli_main(["inspect", str(src), "--json"]), 0)
            self.assertEqual(cli_main(["decompress", str(ctxvid), "-o", str(restored)]), 0)
            fid = measure_kv_fidelity(self.blob, restored.read_bytes(), self.parsed)
            self.assertTrue(fid["shell_exact"])
            self.assertGreater(fid["mean_cosine"], 0.999)

            # Test watch --once on a fresh slot file
            watch_dir = td_path / "slots"
            watch_dir.mkdir()
            w_src = watch_dir / "cold.bin"
            w_src.write_bytes(self.blob)
            self.assertEqual(
                cli_main(["watch", str(watch_dir), "--preset", "near-lossless", "--min-age", "0", "--once"]),
                0,
            )
            self.assertTrue((watch_dir / "cold.ctxvid").exists())


if __name__ == "__main__":
    unittest.main()
