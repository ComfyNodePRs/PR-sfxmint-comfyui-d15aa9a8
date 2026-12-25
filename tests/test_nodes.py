import io
import json
import os
import struct
import unittest
import wave
from unittest import mock

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import nodes  # noqa: E402


def make_pcm_wav(sample_rate: int = 44100, channels: int = 2, n_frames: int = 128) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(struct.pack("<" + "h" * (n_frames * channels), *([1000] * (n_frames * channels))))
    return buf.getvalue()


class TestSFXMintComfyNodes(unittest.TestCase):
    def test_decode_wav_to_audio(self) -> None:
        wav = make_pcm_wav(48000, 2, 64)
        audio = nodes.decode_wav_to_audio(wav)
        self.assertEqual(audio["sample_rate"], 48000)
        self.assertEqual(tuple(audio["waveform"].shape), (1, 2, 64))

    def test_decode_rejects_non_wav(self) -> None:
        with self.assertRaises(RuntimeError):
            nodes.decode_wav_to_audio(b"<html>bad</html>")

    def test_search_sfx_keyless_and_keyed(self) -> None:
        fake_wav = make_pcm_wav(44100, 1, 32)
        search_payload = {
            "candidates": [
                {
                    "slug": "retro-game-coin-52",
                    "title": "8-Bit Coin",
                    "duration_ms": 1000,
                    "acoustics": {"peak_ms": 3, "rms_dbfs": -14.6},
                    "mp3_url": "https://sfxmint.com/dl/retro-game-coin-52.mp3",
                    "page_url": "https://sfxmint.com/sounds/retro-game-coin-52",
                }
            ],
            "closest": [],
        }
        node = nodes.SFXMintSearchSFX()
        with mock.patch.object(nodes, "_http_json", return_value=search_payload):
            audio, slug, url, peak_ms, rms, raw = node.run("coin", "all", 0, 0, False, True, False, "")
            self.assertEqual(slug, "retro-game-coin-52")
            self.assertEqual(peak_ms, 3)
            self.assertAlmostEqual(rms, -14.6)
            self.assertIn("retro-game-coin-52", raw)

        with mock.patch.object(nodes, "_http_json", return_value=search_payload), mock.patch.object(
            nodes, "_http_request", return_value=fake_wav
        ) as req_mock:
            audio, slug, *_ = node.run("coin", "all", 0, 0, False, True, True, "sfx_live_test")
            self.assertEqual(audio["sample_rate"], 44100)
            self.assertIn("trim=1", req_mock.call_args[0][0])

    def test_search_bgm_downloads_loop_wav(self) -> None:
        fake_wav = make_pcm_wav(48000, 2, 48)
        bgm_payload = {
            "tracks": [
                {
                    "slug": "cyber-grid-gb",
                    "title": "Cyber Grid",
                    "collection": "8-bit-chiptune",
                    "bpm": 75,
                    "has_loop": True,
                    "collection_url": "https://sfxmint.com/free-music/8-bit-chiptune",
                }
            ]
        }
        node = nodes.SFXMintSearchBGM()
        with mock.patch.object(nodes, "_http_json", return_value=bgm_payload), mock.patch.object(
            nodes, "_http_request", return_value=fake_wav
        ) as req_mock:
            audio, slug, bpm, *_ = node.run("", "8-bit-chiptune", 0, True, "loop", True, "sfx_live_test")
            self.assertEqual(slug, "cyber-grid-gb")
            self.assertEqual(bpm, 75.0)
            self.assertIn("/dl/music/loop/cyber-grid-gb.wav", req_mock.call_args[0][0])
            self.assertEqual(audio["sample_rate"], 48000)

    def test_generate_voice_passes_reference_order_id(self) -> None:
        fake_wav = make_pcm_wav(48000, 1, 64)
        oid = "ord_0123456789abcdef01234567"
        prev_oid = "ord_fedcba9876543210fedcba98"
        node = nodes.SFXMintGenerateVoice()
        with mock.patch.object(nodes, "_http_json", return_value={"order_id": oid}) as post_mock, mock.patch.object(
            nodes, "_poll_order", return_value={"url": "/api/v1/order-files/tok"}
        ), mock.patch.object(nodes, "_http_request", return_value=fake_wav):
            audio, returned_oid = node.run("Charge!", "commander", "urgent", "en", "", prev_oid, "sfx_live_test")
            self.assertEqual(returned_oid, oid)
            self.assertEqual(post_mock.call_args.kwargs["payload"]["reference_order_id"], prev_oid)
            self.assertEqual(audio["sample_rate"], 48000)

    def test_error_formatting_preserves_pay_url(self) -> None:
        raw = json.dumps({"message": "Need credits.", "pay_url": "https://sfxmint.com/pay/xyz"}).encode()
        msg = nodes._format_api_error(402, raw, needs_auth=True)
        self.assertIn("Need credits.", msg)
        self.assertIn("https://sfxmint.com/pay/xyz", msg)


if __name__ == "__main__":
    unittest.main()
