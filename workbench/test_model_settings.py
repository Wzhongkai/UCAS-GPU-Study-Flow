"""Exercise provider settings and their HTTP contract without real CLI or API calls."""

import http.client
import json
import tempfile
import threading
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import app
import model_settings as prefs
import providers


class SettingsTests(unittest.TestCase):
    def setUp(self):
        stack = self.enterContext(ExitStack())
        root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        stack.enter_context(patch.object(providers.token_store, "file", root / "fixture.dat"))
        stack.enter_context(patch.object(providers, "_current", providers.offline_settings()))
        stack.enter_context(patch.object(prefs, "_seen", None))
        stack.enter_context(patch.object(app, "last_activity", None))
        for api in (providers.antigravity_client, providers.codex_client):
            stack.enter_context(patch.object(api, "available", return_value=True))
            stack.enter_context(patch.object(api, "find_cli", return_value="not-a-public-path"))
        for method in ("chat_antigravity", "chat_codex", "chat_deepseek", "_request"):
            stack.enter_context(
                patch.object(providers, method, side_effect=AssertionError("Unexpected model request"))
            )
        self.mock_key = "unit-test-only-never-send"
        self.cloud = {"key": self.mock_key, "model": "example", "consent": True, "saveKey": False}

    def test_priority_survives_reload_and_old_settings_are_respected(self):
        self.assertEqual(prefs.capabilities()["preferred"], "antigravity")
        for provider in ("codex", "local", "deepseek", "antigravity"):
            with self.subTest(provider=provider):
                payload = dict(provider=provider, model="demo.1", effort="high")
                updated = prefs.update("settings", payload)
                self.assertEqual(updated["preferred"], provider)
                self.assertNotIn("not-a-public-path", json.dumps(updated))
                prefs._seen = None
                self.assertEqual(prefs.capabilities(), updated)
                if provider in prefs.CLI:
                    self.assertEqual(updated["models"][provider], "demo.1")
                    self.assertEqual(updated["efforts"][provider], "high")
        providers.write_pref(cli_provider="codex", codex_model="demo.2")
        self.assertEqual(prefs.capabilities()["models"]["codex"], "demo.2")
        self.assertEqual(prefs.capabilities()["preferred"], "codex")

    def test_session_key_survives_info_and_local_only_without_writing_key(self):
        prefs.update("deepseek", self.cloud)
        for name in ("local", "deepseek", "codex", "antigravity"):
            updated = prefs.update("settings", {"provider": name})
            self.assertTrue(updated["ready"]["deepseek"])
            self.assertFalse(updated["saved"])
            self.assertNotIn(self.mock_key, json.dumps(prefs.capabilities()))
            self.assertEqual(prefs.current().key, self.mock_key)
        self.assertFalse(providers.token_store.file.exists())
        self.assertNotIn(self.mock_key, providers.pref_file().read_text(encoding="utf8"))
        prefs._seen = None
        self.assertFalse(prefs.capabilities()["ready"]["deepseek"])

    def test_deepseek_explicit_save_disable_reuse_and_forget(self):
        self.assertRaises(ValueError, prefs.update, "deepseek", {**self.cloud, "consent": False})
        updated = prefs.update("deepseek", {**self.cloud, "saveKey": True})
        self.assertTrue(updated["saved"])
        prefs._seen = None
        self.assertTrue(prefs.capabilities()["ready"]["deepseek"])
        disabled = prefs.update("deepseek", {"enabled": False})
        self.assertFalse(disabled["ready"]["deepseek"])
        self.assertTrue(disabled["saved"])
        prefs.update("deepseek", {**self.cloud, "key": ""})
        self.assertEqual(prefs.current().key, self.mock_key)
        self.assertRaises(ValueError, prefs.update, "forget", {"provider": "deepseek"})
        self.assertTrue(prefs.capabilities()["saved"])
        forgotten = prefs.update("forget", dict(provider="deepseek", confirmed=True))
        self.assertFalse(forgotten["saved"])
        self.assertFalse(forgotten["ready"]["deepseek"])

    def test_validation_and_current_answer_policy_are_independent(self):
        job = app.rt.Job(lambda event: None)
        prefs.update("settings", dict(provider="antigravity", model="first"))
        chain = app.routing.Chain(job, "antigravity")
        prefs.update("settings", dict(provider="codex", model="next"))
        self.assertEqual(chain.conf.agy_model, "first")
        self.assertEqual(chain.queue, ["antigravity", "deepseek"])
        for bad in (
            dict(provider="other"),
            dict(provider="codex", effort="max"),
            dict(provider="antigravity", model="invalid name"),
        ):
            self.assertRaises(ValueError, prefs.update, "settings", bad)
        self.assertEqual(prefs.capabilities()["preferred"], "codex")
        with patch.object(providers, "test_codex", side_effect=RuntimeError(self.mock_key)):
            with self.assertRaises(RuntimeError) as ctx:
                prefs.probe("codex/test", {})
            self.assertNotIn(self.mock_key, str(ctx.exception))

    def serve(self):
        httpd = app.ThreadingHTTPServer(("127.0.0.1", 0), app.Handler)
        thread = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        thread.start()
        self.addCleanup(httpd.server_close)
        self.addCleanup(thread.join, 2)
        self.addCleanup(httpd.shutdown)

        def request(path, payload=None, headers=None):
            conn = http.client.HTTPConnection("127.0.0.1", httpd.server_port, timeout=3)
            try:
                if payload is None:
                    conn.request("GET", path)
                else:
                    conn.request(
                        "POST",
                        path,
                        json.dumps(payload).encode(),
                        headers if headers is not None else {"X-Flow": "local"},
                    )
                res = conn.getresponse()
                return res.status, res.read().decode()
            finally:
                conn.close()

        return request

    def test_settings_page_and_guarded_http_endpoints(self):
        request = self.serve()
        code, home = request("/")
        self.assertEqual(code, 200)
        self.assertIn('href="/settings"', home)
        self.assertNotIn('target="_blank"', home)
        self.assertNotIn("模型优先级", home)
        self.assertNotIn("routeLog", home)
        for path in ["/settings", "/settings.js", "/policy.js", "/settings.css", "/ui.js"]:
            self.assertEqual(request(path)[0], 200)
        self.assertIn("模型优先级", request("/settings")[1])
        self.assertEqual(request("/api/settings", dict(provider="local"), {})[0], 403)
        self.assertEqual(
            request(
                "/api/settings",
                dict(provider="local"),
                {"X-Flow": "local", "Origin": "https://invalid.example"},
            )[0],
            403,
        )
        self.assertEqual(request("/api/settings", dict(provider="local"))[0], 200)
        status, body = request("/api/deepseek", self.cloud)
        self.assertEqual(status, 200)
        self.assertNotIn(self.mock_key, body)
        for endpoint in ["/api/settings", "/info"]:
            code, body = request(endpoint)
            self.assertEqual(code, 200)
            self.assertIn('"preferred": "local"', body)
            self.assertNotIn(self.mock_key, body)
            self.assertNotIn("not-a-public-path", body)
        changed = dict(id="test-settings", useSettings=True, provider="codex", q="sample")
        self.assertEqual(request("/solve", changed)[0], 409)
        with app.gate:
            for path in ["/api/unload", "/api/codex/test", "/api/antigravity/models"]:
                self.assertEqual(request(path, {})[0], 409)

    def test_last_activity_retains_only_outcome_and_provider_status(self):
        request = self.serve()
        request("/api/deepseek", self.cloud)
        with (
            patch.object(providers, "chat_antigravity", side_effect=OSError("private provider error")),
            patch.object(
                providers, "chat_deepseek", return_value=json.dumps({"steps": ["private answer"] * 8})
            ),
        ):
            status, body = request(
                "/solve",
                dict(
                    id="test-last-activity", provider="antigravity", q="private question", useSettings=True
                ),
            )
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body.splitlines()[-1])["event"], "result")
        activity = json.loads(request("/info")[1])["activity"]
        self.assertEqual(activity["status"], "done")
        self.assertEqual(activity["lines"], ["Agy CLI · 调用失败或连接中断", "DeepSeek · 已采用"])
        for token in [self.mock_key, "private", "not-a-public-path"]:
            self.assertNotIn(token, json.dumps(activity))


if __name__ == "__main__":
    unittest.main()
