#!/usr/bin/env python3
"""Launcher for UCAS GPU Study Flow and its bundled course RAG service.

Works identically on Windows, macOS, and Linux:
  python run.py              # Auto-detect OS & GPU/CPU; runs setup if needed, then launches the workbench
  python run.py rag          # Original knowledge base interface
  python run.py ocr          # Install optional OCR dependencies
  python run.py setup        # Run cross-platform environment setup (deps + llama-server + models)
  python run.py --cpu        # Force pure CPU mode
  python run.py --no-audit   # Disable Pass-2 multi-choice audit for faster CPU inference
  python run.py ai           # Configure optional online AI providers (Antigravity / Codex / DeepSeek)
  python run.py download     # Download / resume local GGUF models only
"""
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def _python_exe() -> str:
    """Prefer repo-local .venv Python when present (handles Linux/macOS PEP 668 cleanly)."""
    cand = (ROOT / ".venv" / "Scripts" / "python.exe") if sys.platform == "win32" else (ROOT / ".venv" / "bin" / "python")
    return str(cand) if cand.is_file() else sys.executable


def _has_runtime() -> bool:
    exe = "llama-server.exe" if sys.platform == "win32" else "llama-server"
    return (
        (ROOT / "models" / "runtime" / exe).is_file()
        or (ROOT / "models" / "runtime-vulkan" / exe).is_file()
        or Path("/opt/homebrew/bin/llama-server").is_file()
        or Path("/usr/local/bin/llama-server").is_file()
        or bool(shutil.which("llama-server"))
    )


def _has_numpy() -> bool:
    py = _python_exe()
    if py == sys.executable:
        try:
            import numpy  # noqa: F401
            return True
        except ImportError:
            return False
    return subprocess.call([py, "-c", "import numpy"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) == 0


def main():
    os.chdir(ROOT)
    args = sys.argv[1:]
    cmd = args[0].lower() if args and not args[0].startswith("-") else "start"
    rest = args[1:] if args and not args[0].startswith("-") else args

    os_name = {"win32": "Windows", "darwin": "macOS"}.get(sys.platform, "Linux")
    print(f"[UCAS-GPU-Study-Flow] 检测到平台: {os_name} ({platform.machine()}) | 模式: {cmd}", flush=True)

    if cmd in ("setup", "init", "install"):
        raise SystemExit(subprocess.call([sys.executable, str(ROOT / "scripts" / "setup_env.py"), *rest]))

    if cmd in ("ai", "config"):
        raise SystemExit(subprocess.call([_python_exe(), str(ROOT / "src" / "setup_ai.py"), *rest]))

    if cmd in ("download", "models"):
        raise SystemExit(subprocess.call([_python_exe(), str(ROOT / "src" / "download_models.py"), *rest]))

    if cmd in ("rebuild", "index"):
        raise SystemExit(subprocess.call([_python_exe(), str(ROOT / "src" / "build_rag.py"), *rest]))

    workbench = ROOT / "workbench"
    if cmd == "ocr":
        raise SystemExit(subprocess.call([_python_exe(), str(workbench / "install_ocr.py")]))
    if cmd not in {"start", "flow", "rag"}:
        raise SystemExit("支持的命令为 start / rag / setup / ocr / download / rebuild / ai。")
    if "--help" in rest or "-h" in rest:
        print("python run.py [start|rag] [--cpu|--gpu] [--no-audit] [--ctx N] [--port N] [--no-browser]")
        print("python run.py setup [--gpu]    python run.py ocr")
        return
    external = cmd != "rag" and (os.getenv("GPU_FLOW_KB") or os.getenv("GPU_FLOW_RUNTIME") or (workbench / "kb.local").is_file() or (workbench / "runtime.local").is_file())
    if not _has_numpy() or (not external and not _has_runtime()):
        print("[首次运行检测] 缺少依赖或 llama-server，自动启动一键环境配置向导...", flush=True)
        rc = subprocess.call([sys.executable, str(ROOT / "scripts" / "setup_env.py")])
        if rc != 0:
            raise SystemExit(rc)

    env = os.environ.copy()
    env.setdefault("GPU_KB_USE_GPU", "auto")
    env.setdefault("GPU_KB_PROC_MODE", "auto")
    env.setdefault("GPU_KB_MULTI_AUDIT", "1")
    env.setdefault("GPU_KB_CTX", "8192")
    env.setdefault("LLAMA_ARG_CACHE_RAM", "512")

    pass_args = []
    i = 0
    while i < len(rest):
        a = rest[i]
        if a == "--cpu":
            env["GPU_KB_USE_GPU"] = "0"
        elif a == "--gpu":
            env["GPU_KB_USE_GPU"] = "1"
        elif a == "--no-audit":
            env["GPU_KB_MULTI_AUDIT"] = "0"
        elif a == "--ctx" and i + 1 < len(rest):
            env["GPU_KB_CTX"] = rest[i + 1]
            i += 1
        else:
            pass_args.append(a)
        i += 1

    entry = ROOT / "src" / "rag_server.py" if cmd == "rag" else workbench / "app.py"
    raise SystemExit(subprocess.call([_python_exe(), "-B", str(entry), *pass_args], env=env))


if __name__ == "__main__":
    main()
