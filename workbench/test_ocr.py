"""Smoke test the actual OCR backends with generated PNG and JPEG samples."""

import io
import os
import unittest
from pathlib import Path

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:
    Image = None

from ocr_local import VENDOR, recognize


def sample(image_format):
    font = ImageFont.truetype(
        str(Path(os.environ["SystemRoot"]) / "Fonts/msyh.ttc"),
        36,
    )
    image = Image.new("RGB", (1000, 260), "white")
    text = "每个线程计算一个元素。\nA. CUDA warp width = 32\nB. index = blockIdx.x * blockDim.x"
    ImageDraw.Draw(image).multiline_text((30, 20), text, font=font, fill="black", spacing=15)
    result = io.BytesIO()
    image.save(result, format=image_format)
    return result.getvalue()


@unittest.skipUnless(Image, "Pillow not installed")
class OcrTests(unittest.TestCase):
    def test_invalid_input(self):
        for raw in (b"", b"corrupt", b"z" * (10 * 1024**2 + 1)):
            with self.subTest(length=len(raw)), self.assertRaises(ValueError):
                recognize(raw)

    @unittest.skipUnless(os.name == "nt", "Requires Windows with Chinese OCR")
    def test_windows_ocr(self):
        self.check_backend("windows")

    @unittest.skipUnless((VENDOR / "rapidocr_onnxruntime").is_dir(), "Install optional OCR dependencies")
    def test_rapidocr(self):
        self.check_backend("rapidocr")

    def check_backend(self, backend):
        if not Path(os.getenv("SystemRoot", ""), "Fonts/msyh.ttc").is_file():
            self.skipTest("Chinese sample font unavailable")
        for image_format in ("PNG", "JPEG"):
            with self.subTest(backend=backend, image_format=image_format):
                result = recognize(sample(image_format), backend=backend)
                print(result)
                self.assertIn("每个线程计算一个元素", result["text"])
                self.assertIn("cuda", result["text"].lower())
                self.assertIn("32", result["text"])
                self.assertEqual(len(result["text"].splitlines()), 3)


if __name__ == "__main__":
    unittest.main()
