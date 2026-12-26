"""Install optional RapidOCR wheels into the prototype's private dependency directory."""

import subprocess
import sys
from pathlib import Path

if __name__ == "__main__":
    base = Path(__file__).resolve().parent
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--target",
            str(base / "_vendor"),
            "-r",
            str(base / "requirements-ocr.txt"),
        ],
        check=True,
    )
