"""Runtime selection must work on an offline laptop with no GPU drivers."""

import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import build_rag
import llama_host
import rag_server


class CpuRuntimeTests(unittest.TestCase):
    def test_cpu_budget(self):
        for logical, expected in [(1, (1, 1)), (4, (2, 2)), (16, (6, 8)), (32, (6, 10))]:
            with (
                self.subTest(logical=logical),
                patch.object(os, "process_cpu_count", return_value=logical, create=True),
            ):
                self.assertEqual(llama_host.cpu_threads(), expected)
                decode, batch = llama_host.cpu_threads(limit=8)
                self.assertLessEqual(decode, batch)
                self.assertLessEqual(batch, logical)

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.cpu = self.root / "models/runtime/llama-server.exe"
        self.vk = self.root / "models/runtime-vulkan/llama-server.exe"
        for exe in (self.cpu, self.vk):
            exe.parent.mkdir(parents=True)
            exe.touch()
        self.enterContext(patch.object(sys, "platform", "win32"))
        self.enterContext(patch.dict(os.environ, LLAMA_SERVER_PATH=""))
        self.enterContext(patch.object(build_rag, "EMB_RUNTIME", None))
        for module in (build_rag, rag_server):
            self.enterContext(patch.object(module, "ROOT", self.root))
        self.enterContext(patch.object(llama_host.shutil, "which", return_value=None))

    def test_cpu_setting_avoids_vulkan_probe_for_both_workers(self):
        with (
            patch.object(rag_server, "USE_GPU", "0"),
            patch.object(rag_server.subprocess, "check_output", side_effect=AssertionError("GPU probe")),
        ):
            self.assertEqual(rag_server.detect_gpu_runtime(), (self.cpu, "cpu", None, 0))
            self.assertEqual(build_rag.find_llama_server(prefer_gpu=False), (self.cpu, False))
            self.assertEqual(build_rag.find_llama_server(prefer_gpu=True), (self.vk, True))

    def test_auto_mode_uses_cpu_for_integrated_graphics_and_keeps_discrete_gpu(self):
        integrated = b"Vulkan0: AMD Radeon(TM) Graphics (8192 MiB, 7300 MiB free)"
        discrete = b"Vulkan1: AMD Radeon RX 6700 XT (12288 MiB, 9000 MiB free)"
        with (
            patch.object(rag_server, "USE_GPU", "auto"),
            patch.object(
                rag_server.subprocess,
                "check_output",
                side_effect=[integrated, integrated + b"\n" + discrete],
            ),
        ):
            self.assertEqual(rag_server.detect_gpu_runtime(), (self.cpu, "cpu", None, 0))
            self.assertEqual(rag_server.detect_gpu_runtime(), (self.vk, "vulkan", "Vulkan1", 12288))

    def test_cpu_only_install_and_vulkan_only_fallback(self):
        self.vk.unlink()
        self.assertEqual(build_rag.find_llama_server(False), (self.cpu, False))
        self.assertEqual(rag_server.detect_gpu_runtime(), (self.cpu, "cpu", None, 0))
        self.cpu.unlink()
        self.vk.touch()
        with patch.object(rag_server, "USE_GPU", "0"):
            self.assertEqual(build_rag.find_llama_server(False), (self.vk, False))
            self.assertEqual(rag_server.detect_gpu_runtime(), (self.vk, "cpu", None, 0))

    def test_legacy_workers_can_open_models_inside_chinese_folders(self):
        base = self.root / "课程资料 期末" / "models"
        exe = base / "runtime" / "llama-server.exe"
        for file in (base / "Qwen3.gguf", base / "embeddings" / "Qwen3-Embedding.gguf"):
            with self.subTest(model=file.name):
                cwd, arg = llama_host.model_location(exe, file)
                self.assertTrue(arg.isascii())
                self.assertEqual(cwd, exe.parent)
                self.assertEqual((cwd / arg).resolve(), file.resolve())

    def test_separate_drives_can_use_the_model_directory_as_cwd(self):
        file = self.root / "课程" / "Qwen3.gguf"
        with patch.object(os.path, "relpath", side_effect=ValueError):
            cwd, arg = llama_host.model_location(self.cpu, file)
        self.assertEqual((cwd, arg), (file.resolve().parent, file.name))

    def test_cpu_loading_defaults_are_worker_local_and_overridable(self):
        with patch.dict(os.environ, {}, clear=True):
            env = llama_host.generation_env("cpu")
            self.assertEqual(env["LLAMA_ARG_CACHE_RAM"], "128")
            self.assertEqual(env["LLAMA_ARG_LOAD_MODE"], "none")
            self.assertEqual(env["LLAMA_ARG_NO_MMAP"], "1")
            self.assertNotIn("LLAMA_ARG_LOAD_MODE", os.environ)
            gpu = llama_host.generation_env("vulkan")
            self.assertEqual(gpu["LLAMA_ARG_CACHE_RAM"], "512")
            self.assertNotIn("LLAMA_ARG_LOAD_MODE", gpu)
            self.assertNotIn("LLAMA_ARG_NO_MMAP", gpu)
        with patch.dict(
            os.environ, {"LLAMA_ARG_CACHE_RAM": "36", "LLAMA_ARG_LOAD_MODE": "mmap"}, clear=True
        ):
            self.assertEqual(llama_host.generation_env("cpu"), os.environ.copy())

    def test_embedding_and_generation_use_same_runtime_without_gpu_embedding_layers(self):
        with patch.object(rag_server, "engine"):
            rag_server.patch_engine_8k_gpu(self.vk, "Vulkan0", "vulkan")
            self.assertEqual(build_rag.find_llama_server(False), (self.vk, False))
            rag_server.patch_engine_8k_gpu(self.cpu, None, "cpu")
            self.assertEqual(build_rag.find_llama_server(False), (self.cpu, False))
