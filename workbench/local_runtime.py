"""Share the existing installation's knowledge, embeddings and weights. Local inference and flow controls."""

import gc
import http.client
import json
import os
import shutil
import socket
import sys
import tempfile
import threading
import time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
cfg = HERE / "kb.local"
KB = Path(
    os.getenv("GPU_FLOW_KB") or (cfg.read_text("utf-8-sig").strip() if cfg.is_file() else HERE.parent)
)
if not (KB / "src/rag_server.py").is_file():
    raise SystemExit("未找到增强版，请将 GPU_FLOW_KB 设为原版增强知识库目录。")
sys.path.insert(0, str(KB / "src"))
os.environ["GPU_KB_PROC_MODE"] = "auto"
os.environ["GPU_KB_CALC_TOOL"] = "0"
import build_rag
import engine
import exercise_templates as et
import rag
import rag_server
import search

rag_server.patch_search_rag()
engine.size = "4B"
runtime_cfg = HERE / "runtime.local"
runtime = Path(
    os.getenv("GPU_FLOW_RUNTIME")
    or (runtime_cfg.read_text("utf-8-sig").strip() if runtime_cfg.is_file() else KB)
)
build_rag.ROOT = runtime
build_rag.EMB_MODEL = runtime / "models" / "embeddings" / build_rag.EMB_MODEL.name
engine.weights = runtime / "models" / engine.models["4B"][0]
cache = tempfile.TemporaryDirectory(prefix="gpu-flow-")
info = {}


def init():
    if info:
        return info
    rag_server.ROOT = runtime
    exe, backend, device, vram = rag_server.detect_gpu_runtime()
    rag_server.patch_engine_8k_gpu(exe, device, backend=backend, vram_mib=vram)
    # The original procedure loader writes on startup, so isolate just that temporary cache.
    data = rag.DATA_DIR
    isolated = Path(cache.name)
    if (data / "procedure_index.npz").is_file():
        shutil.copyfile(data / "procedure_index.npz", isolated / "procedure_index.npz")
    rag_server.ROOT = isolated
    try:
        search.init(data / "knowledge.sqlite3")
    finally:
        rag_server.ROOT = runtime
    info.update(
        records=len(search.records),
        methods=len(et.records()),
        dense=bool(rag._ready),
        backend=backend,
        model="Qwen3-" + engine.size,
        weights=engine.weights.name,
        context=rag_server.CTX_SIZE,
        version="GPU Flow 1",
        runtime=str(runtime),
    )
    return info


def close():
    engine.close()
    rag.close()
    # Older external installations leave the SQLite connection in a reference cycle.
    gc.collect()


class Stopped(Exception):
    pass


class Job:
    def __init__(self, send):
        self.send = send
        self.cancelled = threading.Event()
        self.stream_socket = None
        self.stop_provider = None
        self.used_local_model = False
        self.started = time.monotonic()
        self.pause = threading.Event()
        self.manual = False
        self.after = 1
        self.step = 0

    def control(self, action):
        if action == "pause":
            self.pause.set()
            self._disconnect()
        elif action in ("next", "all"):
            self.manual = action == "next"
            self.pause.clear()
        else:
            raise ValueError("未知流程操作")

    def checkpoint(self, step, note, **fields):
        # A manual stop is armed before publishing the snapshot. Resume cannot be lost.
        self.step = step
        if self.manual and self.after <= step < 8:
            self.pause.set()
        self.send(dict(event="snapshot", step=step, note=note, fields=fields))
        self.check()

    def cancel(self):
        self.cancelled.set()
        self._disconnect()

    def _disconnect(self):
        stop = self.stop_provider
        if stop:
            stop()
        sock = self.stream_socket
        if sock:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    def check(self):
        if self.cancelled.is_set():
            raise Stopped

        if self.pause.is_set():
            self.send(dict(event="paused", step=self.step))
            last = time.monotonic()
            while self.pause.is_set():
                if self.cancelled.wait(0.08):
                    raise Stopped
                if time.monotonic() - last > 4:
                    self.send(dict(event="ping"))
                    last = time.monotonic()
            if self.cancelled.is_set():
                raise Stopped
            self.send(dict(event="resumed", step=self.step))

    def emit(self, event, **data):
        self.check()
        self.send(dict(event=event, **data))

    def phase(self, index, detail):
        self.step = index
        self.emit("stage", step=index, detail=detail)

    def complete(self, prompt, budget, schema=None, show=True, extra=None):
        self.used_local_model = True
        self.check()
        kwargs = dict(
            prompt=prompt,
            n_predict=budget,
            temperature=0,
            stream=True,
            cache_prompt=True,
            stop=["<|im_end|>", "<|im_start|>"],
        )
        if extra:
            kwargs.update(extra, stream=True, n_predict=budget)
        if schema:
            kwargs["json_schema"] = schema
        chunks = []
        while True:
            self.check()
            reason = "interrupted"
            # A long prompt may take several minutes before the first CPU token.
            # The active socket is still closed immediately on pause or stop.
            timeout = 600 if info.get("backend") == "cpu" else 180
            h = http.client.HTTPConnection(engine.host, engine.port, timeout=timeout)
            try:
                h.request(
                    "POST",
                    "/completion",
                    json.dumps(kwargs, ensure_ascii=False).encode("utf8"),
                    {"Content-Type": "application/json", "Authorization": "Bearer " + engine.token},
                )
                # Capture the socket before getresponse transfers ownership to HTTPResponse.
                self.stream_socket = h.sock
                if not (self.pause.is_set() or self.cancelled.is_set()):
                    with h.getresponse() as response:
                        if response.status != 200:
                            raise RuntimeError("本地模型无法接收这次请求，请检查题目长度和显存。")
                        for line in response:
                            if self.pause.is_set() or self.cancelled.is_set():
                                break
                            if not line.startswith(b"data:"):
                                continue
                            data = line[5:].strip()
                            if data == b"[DONE]":
                                break
                            obj = json.loads(data)
                            part = obj.get("content", "")
                            if part:
                                chunks.append(part)
                                if show:
                                    self.send(dict(event="delta", text=part))
                            if obj.get("stop"):
                                reason = (
                                    "limit"
                                    if obj.get("stopped_limit") or obj.get("stop_type") == "limit"
                                    else "done"
                                )
                                break
            except (OSError, http.client.HTTPException):
                if not (self.pause.is_set() or self.cancelled.is_set()) and not chunks:
                    raise
            finally:
                self.stream_socket = None
                h.close()
            restart = self.pause.is_set() and reason == "interrupted"
            self.check()
            if not restart:
                return "".join(chunks), reason
            # Only displayed text is a valid continuation. Incomplete structured fields restart.
            if not show:
                chunks.clear()
            elif chunks:
                kwargs["prompt"] = prompt + "".join(chunks)
                used = len(
                    engine.call(engine.port, "/tokenize", dict(content=kwargs["prompt"], add_special=True))[
                        "tokens"
                    ]
                )
                kwargs["n_predict"] = rag_server.CTX_SIZE - used - 72
                if kwargs["n_predict"] <= 0:
                    return "".join(chunks), "limit"

    def request(self, system, user, schema=None, budget=None, context="", prefix=""):
        self.check()
        engine.start()
        self.check()

        def clean(x):
            return x.replace("<|", "〈|").replace("<think>", "").replace("</think>", "")

        def build():
            mat = ("资料（仅供参考）\n" + clean(context) + "\n\n") if context else ""
            return (
                "<|im_start|>system\n"
                + system
                + "<|im_end|>\n<|im_start|>user\n"
                + mat
                + clean(user)
                + "<|im_end|>\n<|im_start|>assistant\n"
                + clean(prefix)
            )

        while True:
            self.check()
            prompt = build()
            used = len(
                engine.call(engine.port, "/tokenize", dict(content=prompt, add_special=True))["tokens"]
            )
            room = rag_server.CTX_SIZE - used - 72
            if room >= (budget or 500):
                break
            if context:
                context = context[: max(0, len(context) - max(450, len(context) // 4))]
            elif prefix and len(prefix) > 350:
                prefix = prefix[-max(350, len(prefix) // 2) :]
            elif room >= (budget or 100):
                break
            else:
                raise ValueError("原题与材料已占满上下文，请缩短公共材料。题干和选项未自动删减。")
        return self.complete(prompt, budget if schema else room, schema, show=not schema)

    def tag(self, system, user, schema, n_predict=280):
        t = time.monotonic()
        raw, why = self.request(system, user, schema, n_predict)
        if why != "done":
            raise ValueError("字段提取未完成")
        return raw, time.monotonic() - t
