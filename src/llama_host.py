"""Shared CPU defaults for the generation and embedding workers."""

import os
import shutil
import sys
from pathlib import Path


def cpu_threads(limit=6):
    """Keep separate decode/prefill limits within a conservative CPU budget."""
    logical = getattr(os, "process_cpu_count", os.cpu_count)() or 8
    # Approximate physical cores on SMT systems without a platform dependency.
    budget = min(logical, max(2, logical // 2))
    return min(budget, limit), min(budget, 10)


def windows_cpu_server(root):
    """Choose a standalone CPU executable first, even if Vulkan is also installed."""
    cpu = root / "models" / "runtime" / "llama-server.exe"
    if cpu.is_file():
        return cpu
    found = shutil.which("llama-server")
    if found:
        return Path(found)
    # The Vulkan distribution can also execute with all layers on the CPU.
    return root / "models" / "runtime-vulkan" / "llama-server.exe"


def model_location(executable, weights):
    """Older Windows builds can corrupt non-ASCII argv, even when cwd works."""
    model = weights.resolve()
    cwd = executable.parent
    if sys.platform == "win32" and not str(model).isascii():
        try:
            relative = os.path.relpath(model, cwd)
        except ValueError:  # The runtime is on another drive.
            relative = None
        if relative and relative.isascii():
            return cwd, relative
        return model.parent, model.name
    return cwd, str(model)


def generation_env(backend):
    env = os.environ.copy()
    env.setdefault("LLAMA_ARG_CACHE_RAM", "128" if backend == "cpu" else "512")
    if backend == "cpu" and sys.platform == "win32":
        # Repacking can leave both the mapped and optimized tensor buffers
        # resident. Keep repacking, but only load one copy into the worker.
        overrides = ("LLAMA_ARG_LOAD_MODE", "LLAMA_ARG_MMAP", "LLAMA_ARG_NO_MMAP", "LLAMA_ARG_MLOCK")
        if not any(key in env for key in overrides):
            # Each supported llama.cpp generation recognizes its own spelling.
            env.update(LLAMA_ARG_LOAD_MODE="none", LLAMA_ARG_NO_MMAP="1")
    return env
