"""One request-scoped provider chain. Never persist or return API keys or raw errors."""

import http.client
import json
import re
from dataclasses import replace

import local_runtime as rt
import providers

NAMES = {"codex": "Codex CLI", "antigravity": "Agy CLI", "deepseek": "DeepSeek", "local": "Qwen3-4B"}


def capabilities():
    """Only the model names and readiness flags are sent to the UI. No login probes."""
    providers.load_settings()
    conf = providers.current()
    ready = {
        "codex": bool(providers.codex_client.available()),
        "antigravity": bool(providers.antigravity_client.available()),
        "deepseek": conf.has_deepseek,
        "local": True,
    }
    preferred = providers.read_pref().get("cli_provider")
    if preferred == "none":
        preferred = "deepseek" if ready["deepseek"] else "local"
    if preferred not in NAMES:
        preferred = "antigravity"
    return dict(
        preferred=preferred,
        ready=ready,
        models={
            "codex": conf.codex_model,
            "antigravity": conf.agy_model,
            "deepseek": conf.model,
            "local": "Qwen3-4B",
        },
    )


class BadReply(Exception):
    pass


class Paused(Exception):
    pass


class Chain:
    def __init__(self, job, first):
        if first not in NAMES:
            raise ValueError("不支持的模型路线。")
        self.job = job
        self.last = "local"
        self.queue = []
        self.history = []
        if first == "local":
            return
        providers.load_settings()
        cli = first if first in ("codex", "antigravity") else "none"
        self.conf = replace(
            providers.current(),
            cli_provider=cli,
            codex_enabled=cli == "codex",
            agy_enabled=cli == "antigravity",
        )
        self.queue = ([cli] if cli != "none" else []) + ["deepseek"]

    def report(self, name, detail):
        data = {"step": self.job.step, "provider": name, "name": NAMES[name], "detail": detail}
        self.history.append(data)
        self.job.emit("provider", **data)

    def call(self, system, user, verify=None, hidden=False):
        """Skip failed providers for this question. A pause retries the same tier."""
        job = self.job
        while self.queue:
            job.check()
            name = self.queue[0]
            if not getattr(self.conf, "has_" + name):
                self.report(name, "未启用或未配置" if name == "deepseek" else "未找到 CLI")
                self.queue.pop(0)
                continue
            self.report(name, "正在调用")
            client = getattr(providers, name + "_client", None)

            def partial(event):
                if job.cancelled.is_set():
                    raise rt.Stopped
                if job.pause.is_set():
                    raise Paused
                if not hidden and event.get("partial"):
                    job.send(dict(event="replace", text=event["partial"]))

            def attach(sock):
                job.stream_socket = sock
                if job.pause.is_set() or job.cancelled.is_set():
                    job._disconnect()

            partial.attach_socket = attach
            job.stop_provider = client.cancel_active if client else None
            failed = "调用失败或连接中断"
            result = None
            try:
                reply = getattr(providers, "chat_" + name)(self.conf, system, user, partial)
                if not isinstance(reply, str):
                    raise BadReply
                text = reply.split("</think>")[-1].split("<think>")[0].strip()
                if not text:
                    raise BadReply
                result = verify(text) if verify else text
                if result is None:
                    raise BadReply
            except (BadReply, ValueError, KeyError, TypeError):
                failed = "返回内容未通过格式校验"
            except (RuntimeError, OSError, http.client.HTTPException, Paused):
                pass
            finally:
                job.stop_provider = None
                job.stream_socket = None
            retry = job.pause.is_set() and result is None
            job.check()
            if result is not None:
                self.last = name
                self.report(name, "已采用")
                return result
            if not hidden:
                job.emit("replace", text="")
            if retry:
                continue
            self.queue.pop(0)
            self.report(name, failed)
        self.last = "local"
        self.report("local", "本地处理")
        return None

    def tag(self, system, user, schema):
        def verify(raw):
            raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.I)
            fields = json.loads(raw)
            if not isinstance(fields, dict) or set(fields) != set(schema["required"]):
                raise BadReply
            if any(v not in schema["properties"][k]["enum"] for k, v in fields.items()):
                raise BadReply
            return fields

        options = {k: v["enum"] for k, v in schema["properties"].items()}
        obj = self.call(
            system,
            user
            + "\n每个字段必须从其枚举中选择。只返回一个 JSON 对象。\n"
            + json.dumps(options, ensure_ascii=False),
            verify,
            hidden=True,
        )
        if obj is None:
            raw, _ = self.job.tag(system, user, schema, 340)
            obj = verify(raw)
        return obj
