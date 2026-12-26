"""Local screenshot recognition using RapidOCR or the Windows OCR language pack."""

import io
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

MAX_BYTES = 10 * 1024**2
MAX_PIXELS = 24_000_000
MAX_OCR_SIDE = 4000


VENDOR = Path(__file__).resolve().with_name("_vendor")


def _image_tools():
    try:
        from PIL import Image, ImageOps, UnidentifiedImageError
    except ImportError:
        # If only the private dependencies contain Pillow, use that package
        # without registering the other private modules for the service.
        if not (VENDOR / "PIL").is_dir():
            raise ValueError("缺少 Pillow，请先运行 install_ocr.py。") from None
        sys.path.insert(0, str(VENDOR))
        try:
            from PIL import Image, ImageOps, UnidentifiedImageError
        finally:
            sys.path.remove(str(VENDOR))
    return Image, ImageOps, UnidentifiedImageError


def recognize(raw: bytes, backend: str = "auto") -> dict:
    """Return editable OCR text for one PNG or JPEG. Raise ValueError on failure."""
    if not raw or len(raw) > MAX_BYTES:
        raise ValueError("请选择 10 MiB 以内的 PNG 或 JPEG。")
    if backend not in {"auto", "rapidocr", "windows"}:
        raise ValueError("未知的 OCR 引擎。")
    Image, ImageOps, UnidentifiedImageError = _image_tools()
    notices = ["请对照原图检查代码缩进、运算符和选项。"]
    with tempfile.TemporaryDirectory(prefix="gpu-ocr-") as folder:
        prepared = Path(folder, "image.png")
        try:
            with Image.open(io.BytesIO(raw), formats=["PNG", "JPEG"]) as source:
                if source.width * source.height > MAX_PIXELS:
                    raise ValueError("图片超过 2400 万像素，请裁剪题目区域。")
                if getattr(source, "n_frames", 1) != 1:
                    raise ValueError("请选择单帧图片。")
                image = ImageOps.exif_transpose(source)
                if "A" in image.getbands() or "transparency" in image.info:
                    foreground = image.convert("RGBA")
                    surface = Image.new("RGBA", foreground.size, "white")
                    image = Image.alpha_composite(surface, foreground)
                image = image.convert("RGB")
                if max(image.size) > MAX_OCR_SIDE:
                    image.thumbnail((MAX_OCR_SIDE, MAX_OCR_SIDE), Image.Resampling.LANCZOS)
                    notices.append("图片已缩小，文字较小时可裁剪题目后重试。")
                image.save(prepared, format="PNG")
        except (
            OSError,
            SyntaxError,
            UnidentifiedImageError,
            Image.DecompressionBombError,
        ) as exc:
            raise ValueError("无法读取 PNG 或 JPEG 图片。") from exc
        if backend in {"auto", "rapidocr"}:
            if (VENDOR / "rapidocr_onnxruntime").is_dir():
                try:
                    record = _rapidocr(prepared)
                    return _result(record, notices)
                except ValueError:
                    if backend == "rapidocr" or os.name != "nt":
                        raise
                    notices.append("RapidOCR 未能返回文字，已改用 Windows OCR。")
            elif backend == "rapidocr":
                raise ValueError("尚未安装 RapidOCR 依赖，请先运行 install_ocr.py。")
        if os.name != "nt":
            raise ValueError("当前环境无法使用 Windows OCR，请安装 RapidOCR。")
        return _result(_windows(prepared), notices)


def _run(command, timeout):
    try:
        return subprocess.run(
            command,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ValueError("本机 OCR 无法启动或识别超时。") from exc


def _windows(prepared):
    powershell = Path(
        os.environ.get("SystemRoot", "C:/Windows"),
        "System32/WindowsPowerShell/v1.0/powershell.exe",
    )
    script = Path(__file__).with_name("win_ocr.ps1")
    result = _run(
        [
            str(powershell),
            "-NoLogo",
            "-NoProfile",
            "-NonInteractive",
            "-ExecutionPolicy",
            "RemoteSigned",
            "-File",
            str(script),
            str(prepared),
        ],
        35,
    )
    if result.returncode:
        raise ValueError("本机 OCR 识别失败，请检查 Windows OCR 语言支持或换一张图片。")
    try:
        record = json.loads(result.stdout.lstrip("\ufeff"))
        record["engine"] = f"Windows OCR ({record['language']})"
        return record
    except (json.JSONDecodeError, KeyError, TypeError) as exc:
        raise ValueError("本机 OCR 返回了无法解析的结果。") from exc


def _rapidocr(prepared):
    # Keep private OCR libraries separate from the parent service's Python imports.
    result = _run([sys.executable, "-I", "-B", str(Path(__file__).resolve()), str(prepared)], 40)
    if result.returncode:
        raise ValueError("RapidOCR 无法完成识别，请检查独立依赖或换一张图片。")
    try:
        return json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise ValueError("RapidOCR 返回了无法解析的结果。") from exc


def _result(record, notices):
    try:
        lines = [line["text"].strip() for line in record["lines"] if line["text"].strip()]
        engine = record["engine"]
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError("本机 OCR 返回了无法解析的结果。") from exc
    # Correct inserted Chinese spacing without rewriting code or punctuation.
    han = r"[\u3400-\u9fff]"
    lines = [re.sub(rf"(?<={han})[ \t]+(?={han}|[，。？！：、）])", "", line) for line in lines]
    if not lines:
        raise ValueError("未识别到文字，请上传更清晰的题目图片。")
    if record.get("low_scores"):
        notices.append("部分文字的识别置信度较低，请对照原图检查。")
    return {"text": "\n".join(lines), "engine": engine, "warnings": notices}


def _group_boxes(detected):
    # OCR may emit several text boxes for one physical line, e.g. a code expression.
    regions = []
    for box, text, _ in detected:
        x = min(float(point[0]) for point in box)
        ys = [float(point[1]) for point in box]
        center = (min(ys) + max(ys)) / 2
        regions.append((center, x, max(ys) - min(ys), text))
    rows = []
    for region in sorted(regions):
        center, _, height, _ = region
        if rows and abs(center - rows[-1][0][0]) <= min(height, rows[-1][0][2]) * 0.42:
            rows[-1].append(region)
        else:
            rows.append([region])
    return [" ".join(item[3] for item in sorted(row, key=lambda item: item[1])) for row in rows]


def _rapid_worker(path):
    sys.path.insert(0, str(VENDOR))
    from rapidocr_onnxruntime import RapidOCR

    reader = RapidOCR(intra_op_num_threads=2, inter_op_num_threads=1)
    detected, _ = reader(Path(path).read_bytes())
    detected = detected or []
    lines = _group_boxes(detected)
    print(
        json.dumps(
            {
                "engine": "RapidOCR / PP-OCRv4 (ONNX CPU)",
                "lines": [{"text": line} for line in lines],
                "low_scores": any(item[2] < 0.85 for item in detected),
            },
            ensure_ascii=True,
        )
    )


if __name__ == "__main__":
    _rapid_worker(sys.argv[1])
