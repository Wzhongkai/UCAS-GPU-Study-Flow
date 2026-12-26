"""Single-slot loopback service. The workbench does not store uploaded questions."""

import argparse
import http.client
import json
import re
import threading
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import flow
import routing
import model_settings
import local_runtime as rt

ROOT = Path(__file__).resolve().parent
gate = threading.Lock()
active = {}
last_activity = None
guard = threading.Lock()
ocr_lock = threading.Lock()
files = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
    "/policy.js": ("policy.js", "text/javascript; charset=utf-8"),
    "/settings": ("settings.html", "text/html; charset=utf-8"),
    "/settings.html": ("settings.html", "text/html; charset=utf-8"),
    "/settings.js": ("settings.js", "text/javascript; charset=utf-8"),
    "/settings.css": ("settings.css", "text/css; charset=utf-8"),
    "/ui.js": ("ui.js", "text/javascript; charset=utf-8"),
}


def with_display_options(result, question):
    """Supply labels for comparison only, after the answer is final."""
    pick = result.get("pick")
    if not pick or result.get("status") != "done" or not isinstance(question, str):
        return result
    parsed = flow.search.parse(flow.clean_options(question.strip()))
    if parsed and set(pick) <= {o["letter"] for o in parsed["options"]}:
        return dict(result, displayOptions=parsed["options"])
    return result


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def begin(self, code, mime, size=None):
        self.send_response(code)
        self.send_header("Content-Type", mime)
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        # Only the same-origin workbench may display the standalone settings page.
        parent = "'self'" if urlparse(self.path).path in ("/settings", "/settings.html") else "'none'"
        self.send_header(
            "Content-Security-Policy",
            f"default-src 'self'; img-src 'self' blob:; base-uri 'none'; frame-ancestors {parent}; object-src 'none'",
        )
        if size is not None:
            self.send_header("Content-Length", str(size))
        self.end_headers()

    def reply(self, data, code=200, mime="application/json; charset=utf-8"):
        b = data if isinstance(data, bytes) else json.dumps(data, ensure_ascii=False).encode()
        self.begin(code, mime, len(b))
        self.wfile.write(b)

    def ok(self):
        port = self.server.server_port
        host = self.headers.get("Host")
        return (
            host in {f"127.0.0.1:{port}", f"localhost:{port}"}
            and self.headers.get("Origin", "http://" + host) == "http://" + host
            and self.headers.get("Sec-Fetch-Site") != "cross-site"
        )

    def do_GET(self):
        if not self.ok():
            return self.reply({}, 403)
        path = urlparse(self.path).path
        if path == "/api/settings":
            return self.reply(routing.capabilities())
        if path == "/info":
            info = {k: v for k, v in rt.info.items() if k != "runtime"}
            info["providers"] = routing.capabilities()
            with guard:
                info["activity"] = last_activity
            info["loaded"] = bool(rt.engine.proc and rt.engine.proc.poll() is None)
            info["localInstalled"] = (
                rt.engine.weights.is_file()
                and rt.engine.weights.stat().st_size == rt.engine.models["4B"][1]
            )
            return self.reply(info)
        if path in files:
            name, mime = files[path]
            return self.reply((ROOT / name).read_bytes(), mime=mime)
        self.reply({}, 404)

    def do_POST(self):
        if not self.ok() or self.headers.get("X-Flow") != "local":
            return self.reply({}, 403)
        try:
            length = int(self.headers.get("Content-Length", "0"))
            upload = self.path == "/ocr"
            if not 0 < length <= (10 * 1024**2 if upload else 400000):
                return self.reply({"error": "内容为空或超过大小限制。"}, 413)
            raw = self.rfile.read(length)
            if upload:
                import ocr_local

                backend = self.headers.get("X-OCR", "auto")
                if backend not in {"auto", "windows", "rapidocr"}:
                    raise ValueError("未知 OCR 引擎")
                with ocr_lock:
                    return self.reply(ocr_local.recognize(raw, backend=backend))
            d = json.loads(raw)
            if not isinstance(d, dict):
                raise ValueError("无效输入")
            if self.path.startswith("/api/"):
                action = self.path[5:]
                if action in ("settings", "deepseek", "forget"):
                    return self.reply(model_settings.update(action, d))
                if action not in (
                    "models",
                    "codex/models",
                    "antigravity/models",
                    "codex/test",
                    "antigravity/test",
                    "unload",
                ):
                    return self.reply({}, 404)
                # The CLIs and the model slot each have a single active process.
                if not gate.acquire(False):
                    return self.reply({"error": "请先完成或停止当前解题，再测试连接或释放模型。"}, 409)
                try:
                    if action == "unload":
                        rt.engine.close()
                        return self.reply({"ok": True})
                    return self.reply(model_settings.probe(action, d))
                finally:
                    gate.release()
            if self.path == "/review":
                return self.reply(with_display_options(flow.revise(d), d.get("q")))
            if self.path == "/exit":
                if gate.locked() or ocr_lock.locked():
                    return self.reply({"error": "请先停止任务。"}, 409)
                self.reply({"ok": True})
                threading.Thread(target=self.server.shutdown, daemon=True).start()
                return
            key = d.get("id", "")
            if not isinstance(key, str) or not re.fullmatch(r"[a-zA-Z0-9-]{8,70}", key):
                raise ValueError("无效的任务编号。")
            if self.path == "/control":
                with guard:
                    job = active.get(key)
                    if job:
                        job.control(d.get("action"))
                return self.reply({"active": bool(job)})
            if self.path == "/cancel":
                with guard:
                    job = active.get(key)
                if job:
                    job.cancel()
                return self.reply({"stopped": bool(job)})
            if self.path != "/solve":
                return self.reply({}, 404)
            if (
                d.get("useSettings") is True
                and d.get("mode") != "rules"
                and d.get("route") != "tools"
                and d.get("provider") != routing.capabilities()["preferred"]
            ):
                return self.reply({"error": "模型优先级刚刚变更，请确认当前设置后重新提交。"}, 409)
            if not gate.acquire(False):
                return self.reply({"error": "单线程正在解答上一题，请稍候。"}, 409)
            try:
                self.handle_job(key, d)
            finally:
                gate.release()
        except (BrokenPipeError, ConnectionError):
            return
        except (ValueError, RuntimeError, TypeError) as e:
            return self.reply({"error": str(e)[:220]}, 400)
        except Exception:
            traceback.print_exc()
            return self.reply({"error": "本地服务执行失败，请检查依赖与模型配置。"}, 500)

    def handle_job(self, key, d):
        # Only retain controlled status strings. Never keep prompts, answers or errors.
        attempts = {}

        def record(status):
            global last_activity
            lines = [f"{routing.NAMES[name]} · {detail}" for name, detail in attempts.items()]
            if job.used_local_model:
                lines.append("Qwen3-4B · 已调用")
            elif status == "done" and not any(v == "已采用" for v in attempts.values()):
                lines.append("本地程序 · 已处理")
            if not lines:
                lines.append("正在准备" if status == "running" else "未调用模型")
            with guard:
                last_activity = dict(status=status, lines=lines)

        def send(obj):
            kind = obj["event"]
            if kind == "provider" and obj["provider"] != "local":
                attempts[obj["provider"]] = obj["detail"]
                record("running")
            elif kind in ("cancelled", "error", "result", "paused", "resumed", "stage"):
                record(
                    {"result": "done", "cancelled": "cancelled", "error": "error", "paused": "paused"}.get(
                        kind, "running"
                    )
                )
            self.wfile.write((json.dumps(obj, ensure_ascii=False) + "\n").encode())
            self.wfile.flush()

        job = rt.Job(send)
        job.manual = d.get("review") is True
        job.after = max(1, min(8, int(d.get("after", 1))))
        with guard:
            active[key] = job
        try:
            record("running")
            self.begin(200, "application/x-ndjson; charset=utf-8")
            result = flow.answer(d, job)
            # Local runs already sent their parsed options. External runs retain
            # the original question as their editable stem, including all options.
            if not getattr(job, "parsed", None):
                result = with_display_options(result, d.get("q"))
            job.emit("result", **result)
        except rt.Stopped:
            send({"event": "cancelled"})
        except (ConnectionError, BrokenPipeError):
            job.cancel()
            record("cancelled")
        except Exception as e:
            if job.cancelled.is_set():
                send({"event": "cancelled"})
            else:
                traceback.print_exc()
                send(
                    {
                        "event": "error",
                        "error": str(e)[:240]
                        if isinstance(e, (ValueError, RuntimeError))
                        else "处理失败，请查看本机服务日志。",
                    }
                )
        finally:
            with guard:
                active.pop(key, None)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=17651)
    parser.add_argument("--no-browser", action="store_true")
    opt = parser.parse_args()
    url = f"http://127.0.0.1:{opt.port}/"
    try:
        httpd = ThreadingHTTPServer(("127.0.0.1", opt.port), Handler)
    except OSError:
        try:
            c = http.client.HTTPConnection("127.0.0.1", opt.port, timeout=3)
            c.request("GET", "/info")
            if json.loads(c.getresponse().read())["version"] == "GPU Flow 1":
                if not opt.no_browser:
                    webbrowser.open(url)
                print("已启动", url)
                return
        except Exception:
            pass
        raise SystemExit("端口被占用。可用 --port 指定其他端口。")
    with httpd:
        rt.init()
        print("GPU Flow 已启动", url, flush=True)
        if not opt.no_browser:
            webbrowser.open(url)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            rt.close()


if __name__ == "__main__":
    main()
