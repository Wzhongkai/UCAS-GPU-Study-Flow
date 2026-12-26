"""Model preferences for the workbench. Never send credentials or local paths to the client."""

import http.client
import threading

import providers

# The legacy settings module also serves run.py ai. Re-read its files after an
# external change, but don't discard a session-only key on every GET or solve.
_lock = threading.RLock()
_seen = None
CLI = ("antigravity", "codex")


def _revision():
    def stamp(path):
        try:
            stat = path.stat()
            return (path, stat.st_mtime_ns, stat.st_size)
        except OSError:
            return (path, None)

    return stamp(providers.pref_file()), stamp(providers.token_store.file)


def current():
    global _seen
    with _lock:
        revision = _revision()
        if _seen != revision:
            providers.load_settings()
            _seen = revision
        return providers.current()


def capabilities():
    with _lock:
        conf = current()
        pref = providers.read_pref()
        ready = {
            "antigravity": bool(providers.antigravity_client.available()),
            "codex": bool(providers.codex_client.available()),
            "deepseek": conf.has_deepseek,
            "local": True,
        }
        preferred = pref.get("cli_provider")
        if preferred not in (*CLI, "none"):
            if pref.get("codex_auto") is True and pref.get("agy_auto") is False:
                preferred = "codex"
            else:
                preferred = "antigravity" if pref.get("agy_auto", True) is True else "none"
        if preferred == "none":
            preferred = pref.get("flow_without_cli")
            if preferred not in ("local", "deepseek"):
                preferred = "deepseek" if ready["deepseek"] else "local"
        return dict(
            preferred=preferred,
            ready=ready,
            models={
                "antigravity": conf.agy_model,
                "codex": conf.codex_model,
                "deepseek": conf.model or providers.DEFAULT_MODEL,
                "local": "Qwen3-4B",
            },
            efforts={"antigravity": conf.agy_effort, "codex": conf.codex_effort},
            saved=providers.BASE in providers.token_store.saved(),
        )


def update(action, data):
    """Settings writes use the same validation and key store as the course app."""
    global _seen
    with _lock:
        current()
        if action == "settings":
            name = data.get("provider")
            if name in CLI:
                providers.configure({**data, "provider": name, "enabled": True})
            elif name in ("local", "deepseek"):
                # Selecting a local-only route never deletes or enables an API key.
                providers.configure({"provider": "cli", "choice": "none"})
                providers.write_pref(flow_without_cli=name)
            else:
                raise ValueError("请选择 Agy CLI、Codex CLI、DeepSeek 或仅本地。")
        elif action == "deepseek":
            providers.configure({**data, "provider": "deepseek"})
        elif action == "forget":
            if data.get("provider") != "deepseek" or data.get("confirmed") is not True:
                raise ValueError("请先确认清除 DeepSeek 密钥。")
            providers.clear("deepseek")
        else:
            raise ValueError("未知设置操作。")
        _seen = _revision()
        return capabilities()


def probe(action, data):
    """Only explicit button presses can run a test or request a model list."""
    current()
    try:
        if action == "antigravity/models":
            return {"models": providers.antigravity_models()}
        if action == "codex/models":
            return {"models": providers.codex_models()}
        if action == "models":
            models = providers.models({**data, "provider": "deepseek"})
            return {"models": models}
        if action == "antigravity/test":
            providers.test_antigravity(data)
        elif action == "codex/test":
            providers.test_codex(data)
        else:
            raise ValueError("未知测试操作。")
        return {"ok": True}
    except (OSError, RuntimeError, http.client.HTTPException) as exc:
        # Provider errors may contain local paths, stderr or account details.
        if action == "models":
            raise RuntimeError("无法获取 DeepSeek 模型，请检查密钥与网络。") from exc
        raise RuntimeError("CLI 未能完成请求，请检查安装、登录状态和模型名称。") from exc
