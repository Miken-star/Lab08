"""
Unit tests for the standalone `translator.py` module (Lab 09).

Run with:
    python -m unittest test_translator.py -v
"""

from __future__ import annotations

import unittest
from unittest.mock import AsyncMock, patch

import httpx

from translator import detect_language, translate_text


class TestTranslatorModule(unittest.TestCase):
    """Test language detection, VI <-> EN translation, and error handling."""

    def test_detect_language_vietnamese(self) -> None:
        sample_vi = "Khách sạn ở Đà Nẵng rất sạch sẽ, nhân viên thân thiện nhưng giá phòng hơi cao."
        detected = detect_language(sample_vi)
        self.assertEqual(detected, "vi")

    def test_detect_language_english(self) -> None:
        sample_en = "The boutique hotel in Kyoto had spotless rooms and friendly staff."
        detected = detect_language(sample_en)
        self.assertEqual(detected, "en")

    def test_translate_vietnamese_to_english(self) -> None:
        sample_vi = (
            "Tôi muốn đặt phòng khách sạn gần Hồ Hoàn Kiếm ở Hà Nội cho hai đêm vào cuối tuần này."
        )
        result = translate_text(sample_vi, src="auto", dest="en")

        self.assertIsInstance(result, dict)
        self.assertTrue(result["success"], msg=f"Translation failed: {result.get('error')}")
        self.assertIsNone(result["error"])
        self.assertEqual(result["original_text"], sample_vi)
        self.assertEqual(result["src_lang"], "vi")
        self.assertEqual(result["dest_lang"], "en")

        translated = result["translated_text"].strip()
        self.assertTrue(len(translated) > 0, "Translated English text must not be empty.")
        self.assertNotEqual(
            translated.lower(),
            sample_vi.lower(),
            "Translated text must differ from the original Vietnamese string.",
        )

    def test_translate_english_to_vietnamese(self) -> None:
        sample_en = (
            "The breakfast food was delicious and the service at the front desk was very helpful."
        )
        result = translate_text(sample_en, src="auto", dest="vi")

        self.assertIsInstance(result, dict)
        self.assertTrue(result["success"], msg=f"Translation failed: {result.get('error')}")
        self.assertIsNone(result["error"])
        self.assertEqual(result["original_text"], sample_en)
        self.assertEqual(result["src_lang"], "en")
        self.assertEqual(result["dest_lang"], "vi")

        translated = result["translated_text"].strip()
        self.assertTrue(len(translated) > 0, "Translated Vietnamese text must not be empty.")
        self.assertNotEqual(
            translated.lower(),
            sample_en.lower(),
            "Translated text must differ from the original English string.",
        )

    def test_empty_input_handling(self) -> None:
        self.assertEqual(detect_language("   "), "unknown")
        res = translate_text("   ", src="auto", dest="en")
        self.assertTrue(res["success"])
        self.assertEqual(res["translated_text"], "   ")
        self.assertEqual(res["src_lang"], "unknown")

    @patch("translator._translate_text_async", new_callable=AsyncMock)
    def test_network_error_handled_gracefully(self, mock_translate: AsyncMock) -> None:
        mock_translate.side_effect = httpx.ConnectError("Simulated network outage")
        sample = "Xin chào Việt Nam"
        res = translate_text(sample, src="auto", dest="en")

        self.assertFalse(res["success"])
        self.assertIsNotNone(res["error"])
        self.assertIn("Simulated network outage", res["error"])
        self.assertEqual(res["original_text"], sample)
        self.assertEqual(res["translated_text"], sample)


if __name__ == "__main__":
    unittest.main(verbosity=2)
