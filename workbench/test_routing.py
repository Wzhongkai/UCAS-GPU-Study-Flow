"""Provider chain tests. All provider entry points and model operations are mocked."""

import json
import unittest
from contextlib import ExitStack
from dataclasses import dataclass
from unittest.mock import patch

import flow
import direct
import local_runtime as rt
import routing


@dataclass(frozen=True)
class Settings:
    cli_provider: str = "none"
    codex_enabled: bool = False
    agy_enabled: bool = False
    has_deepseek: bool = True

    @property
    def has_codex(self):
        return self.cli_provider == "codex" and self.codex_enabled

    @property
    def has_antigravity(self):
        return self.cli_provider == "antigravity" and self.agy_enabled


class RoutingTests(unittest.TestCase):
    def setUp(self):
        stack = self.enterContext(ExitStack())
        self.load = stack.enter_context(patch.object(routing.providers, "load_settings"))
        stack.enter_context(patch.object(routing.model_settings, "_seen", None))
        stack.enter_context(patch.object(routing.providers.token_store, "saved", return_value=set()))
        stack.enter_context(patch.object(routing.providers, "current", return_value=Settings()))
        self.chat = {
            name: stack.enter_context(
                patch.object(
                    routing.providers,
                    "chat_" + name,
                    side_effect=AssertionError(f"Unexpected provider call {name}"),
                )
            )
            for name in ("codex", "antigravity", "deepseek")
        }
        self.cancel_cli = {
            name: stack.enter_context(
                patch.object(getattr(routing.providers, name + "_client"), "cancel_active")
            )
            for name in ("codex", "antigravity")
        }
        self.events = []
        self.job = rt.Job(self.events.append)
        self.local_tags = stack.enter_context(
            patch.object(
                self.job,
                "tag",
                side_effect=AssertionError("Unexpected local schema inference"),
            )
        )
        self.local_text = stack.enter_context(
            patch.object(
                self.job,
                "request",
                side_effect=AssertionError("Unexpected local inference"),
            )
        )
        stack.enter_context(
            patch.object(flow.engine, "start", side_effect=AssertionError("Real engine start"))
        )
        stack.enter_context(
            patch.object(flow.engine, "call", side_effect=AssertionError("Real engine call"))
        )
        stack.enter_context(patch("subprocess.Popen", side_effect=AssertionError("Real subprocess")))
        stack.enter_context(patch("socket.create_connection", side_effect=AssertionError("Real network")))
        stack.enter_context(patch.object(flow.rag, "hybrid_find", return_value=[]))
        stack.enter_context(patch.object(flow.et, "match", return_value=None))
        stack.enter_context(patch.object(flow.math_tools, "solve", return_value=None))
        stack.enter_context(patch.object(flow.course_checks, "solve", return_value=None))
        stack.enter_context(
            patch.object(
                flow.server,
                "question_context",
                return_value={"context": "测试用课件", "sources": []},
            )
        )
        self.original = stack.enter_context(
            patch.object(
                flow,
                "original_response",
                side_effect=AssertionError("Unexpected local solution"),
            )
        )

    def test_default_first_tier(self):
        conf = routing.providers.offline_settings()
        with (
            patch.object(routing.providers, "current", return_value=conf),
            patch.object(routing.providers, "read_pref", return_value={}),
            patch.object(routing.providers.codex_client, "available", return_value=True),
            patch.object(routing.providers.antigravity_client, "available", return_value=True),
        ):
            self.assertEqual(routing.capabilities()["preferred"], "antigravity")

    def providers_adopted(self):
        return [
            event["provider"]
            for event in self.events
            if event["event"] == "provider" and event["detail"] == "已采用"
        ]

    def test_choose_only_the_requested_cli(self):
        q = {"q": "CUDA 的核函数如何声明？"}
        for chosen, inactive in (("codex", "antigravity"), ("antigravity", "codex")):
            with self.subTest(provider=chosen):
                self.events.clear()
                for mocked in self.chat.values():
                    mocked.reset_mock()
                self.chat[chosen].side_effect = [self.reply()]
                result = flow.answer({**q, "provider": chosen}, self.job)
                self.assertEqual(result["status"], "done")
                self.assertEqual(self.providers_adopted(), [chosen])
                self.assertEqual(self.chat[chosen].call_count, 1)
                conf = self.chat[chosen].call_args.args[0]
                self.assertEqual(conf.cli_provider, chosen)
                self.assertTrue(getattr(conf, "has_" + chosen))
                self.assertFalse(getattr(conf, "has_" + inactive))
                self.chat[inactive].assert_not_called()
                self.chat["deepseek"].assert_not_called()
                self.original.assert_not_called()

    @staticmethod
    def reply(**overrides):
        fields = dict(
            kind="问答",
            status="done",
            pick="",
            value="",
            steps=[
                "题型与题目",
                "规范表述",
                "给定条件",
                "适用定义",
                "选用方法",
                "解题结果",
                "核对结果",
                "核函数用 __global__ 声明。",
            ],
        )
        return json.dumps({**fields, **overrides}, ensure_ascii=False)

    def test_direct_one_request_eight_snapshots_with_original_input(self):
        question = "选出正确声明。\nA\n__global__\nB\n__host__"
        shared = "__global__ void f(float* a) { a[0] = 1; }"
        steps = ["核对结果" + str(i) for i in range(1, 9)]
        self.chat["antigravity"].side_effect = [self.reply(kind="单选", pick="A", steps=steps)]
        with patch.object(flow, "prepare", side_effect=AssertionError("Unexpected local parsing")):
            result = flow.answer(
                dict(q=question, shared=shared, provider="antigravity", mode="model"), self.job
            )
        self.assertEqual((result["pick"], result["proof"]), ("A", steps[-1]))
        self.chat["antigravity"].assert_called_once()
        _, system, user, _ = self.chat["antigravity"].call_args.args
        self.assertEqual(user, "公共材料\n" + shared + "\n\n当前题目\n" + question)
        self.assertIn("8 个非空字符串", system)
        self.assertNotIn("测试用课件", user)
        self.local_tags.assert_not_called()
        flow.rag.hybrid_find.assert_not_called()
        flow.server.question_context.assert_not_called()
        flow.et.match.assert_not_called()
        flow.math_tools.solve.assert_not_called()
        flow.course_checks.solve.assert_not_called()
        self.local_text.assert_not_called()
        self.original.assert_not_called()
        snaps = [e for e in self.events if e["event"] == "snapshot"]
        self.assertEqual([s["step"] for s in snaps], list(range(1, 9)))
        for snap, content in zip(snaps, steps):
            self.assertIn(content, json.dumps(snap, ensure_ascii=False))
        self.assertEqual(snaps[0]["fields"], {"q": question, "shared": shared})
        self.assertEqual(snaps[2]["fields"]["stem"], question)
        self.assertEqual(snaps[5]["fields"]["pick"], "A")
        self.assertEqual(
            [e["items"] for e in self.events if e["event"] == "sources"],
            [[dict(id="", title="本题知识依据", body=steps[3])]],
        )
        self.assertFalse(any(e["event"] in ("replace", "delta") for e in self.events))

    def test_external_review_waits_at_each_step_without_extra_calls(self):
        self.chat["deepseek"].side_effect = [self.reply()]
        self.job.manual = True

        def resume(event):
            self.events.append(event)
            if event["event"] == "paused":
                self.job.control("next")

        self.job.send = resume
        result = flow.answer(dict(q="示例", provider="deepseek", defaults=False), self.job)
        self.assertEqual(result["status"], "done")
        self.assertEqual([e["step"] for e in self.events if e["event"] == "paused"], list(range(1, 8)))
        self.chat["deepseek"].assert_called_once()
        self.assertNotIn("两位小数", self.chat["deepseek"].call_args.args[1])
        self.chat["antigravity"].assert_not_called()
        self.chat["codex"].assert_not_called()

    def test_malformed_external_reply_skips_to_valid_provider_once(self):
        self.chat["antigravity"].side_effect = [self.reply(steps=["少了一步"] * 7)]
        self.chat["deepseek"].side_effect = ["```json\n" + self.reply(kind="多选", pick="A, C") + "\n```"]
        q = "多选题\nA. 甲\nB. 乙\nC. 丙"
        result = flow.answer(
            dict(q=q, provider="antigravity", keywords="共享内存", route="notes", notes="修订依据"),
            self.job,
        )
        self.assertEqual(result["pick"], "AC")
        self.assertEqual(self.providers_adopted(), ["deepseek"])
        for name in ("antigravity", "deepseek"):
            self.chat[name].assert_called_once()
            prompt = self.chat[name].call_args.args[2]
            self.assertIn(q, prompt)
            self.assertIn("共享内存", prompt)
            self.assertIn("修订依据", prompt)
        self.assertEqual(sum(e["event"] == "snapshot" for e in self.events), 8)
        self.assertNotIn("少了一步", json.dumps(self.events, ensure_ascii=False))
        self.original.assert_not_called()

    def test_external_format_checks(self):
        for fields in (
            dict(kind="单选", pick="AC"),
            dict(kind="多选", pick="AA"),
            dict(kind="单选", pick=""),
            dict(kind="单选", pick="X"),
            dict(value=True),
            dict(steps=[""] * 8),
            dict(steps=["合法"] * 9),
            dict(status="error"),
            dict(kind="问答", pick="C"),
        ):
            with self.subTest(fields=fields), self.assertRaises(routing.BadReply):
                direct.parse_reply(self.reply(**fields))
        numbered = {str(i): str(i) + "号结果" for i in reversed(range(1, 9))}
        _, pick, value, status, steps = direct.parse_reply(
            self.reply(steps=numbered, status="review", kind="单选", pick="B", value=0)
        )
        self.assertEqual((pick, value, status, steps[0]), ("", "0", "review", "1号结果"))

    def test_pause_during_external_generation_retries_only_same_tier(self):
        def pause_once(_conf, _system, _prompt, emit):
            if self.chat["codex"].call_count > 1:
                return self.reply()
            self.job.control("pause")
            emit({"partial": "unfinished structured reply"})
            raise AssertionError("pause should interrupt generation")

        def resume(event):
            self.events.append(event)
            if event["event"] == "paused":
                self.job.control("all")

        self.job.send = resume

        self.chat["codex"].side_effect = pause_once
        result = flow.answer(dict(q="试题", provider="codex"), self.job)
        self.assertEqual(result["status"], "done")
        self.assertEqual(self.chat["codex"].call_count, 2)
        self.chat["deepseek"].assert_not_called()
        self.assertEqual(self.providers_adopted(), ["codex"])
        self.assertEqual(sum(e["event"] == "paused" for e in self.events), 1)
        self.assertEqual(sum(e["event"] == "snapshot" for e in self.events), 8)
        self.assertNotIn("unfinished structured reply", json.dumps(self.events))

    def test_notes_are_only_sent_when_requested(self):
        self.chat["deepseek"].side_effect = [self.reply()]
        flow.answer(dict(q="原题", provider="deepseek", notes="未选择的参考资料"), self.job)
        self.assertEqual(self.chat["deepseek"].call_args.args[2], "原题")
        with self.assertRaises(ValueError):
            flow.answer(dict(q="原题", provider="deepseek", route="notes", notes=" "), self.job)
        self.chat["deepseek"].assert_called_once()

    def test_external_stop_before_reply_keeps_fallback_idle(self):
        def stop(_conf, _system, _prompt, emit):
            emit({"partial": '{"kind":"单选"'})
            self.job.cancel()
            return self.reply()

        self.chat["codex"].side_effect = stop
        with self.assertRaises(rt.Stopped):
            flow.answer(dict(q="示例", provider="codex"), self.job)
        self.chat["deepseek"].assert_not_called()
        self.local_text.assert_not_called()
        self.assertFalse(any(e["event"] in ("replace", "snapshot", "delta") for e in self.events))

    def test_fallback_to_deepseek_then_local_without_trying_other_cli(self):
        chain = routing.Chain(self.job, "antigravity")
        self.job.chain = chain
        self.chat["antigravity"].side_effect = RuntimeError("CLI failed")
        self.chat["deepseek"].side_effect = ["来自 DeepSeek", OSError("API failed")]
        self.local_text.side_effect = None
        self.local_text.return_value = ("来自本地", "done")
        self.assertEqual(flow.model_text(self.job, "系统提示", "第一段"), ("来自 DeepSeek", "done"))
        self.assertEqual(chain.queue, ["deepseek"])
        self.assertEqual(flow.model_text(self.job, "系统提示", "第二段"), ("来自本地", "done"))
        self.assertEqual(chain.last, "local")
        self.chat["antigravity"].assert_called_once()
        self.chat["codex"].assert_not_called()
        self.assertEqual(self.chat["deepseek"].call_count, 2)
        self.local_text.assert_called_once()

    def test_choice_uses_local_solution_after_both_providers_fail(self):
        self.chat["codex"].side_effect = RuntimeError("CLI unavailable")
        self.chat["deepseek"].side_effect = RuntimeError("API unavailable")
        self.local_tags.side_effect = None
        self.local_tags.return_value = (
            '{"主题":"指令与架构","所求":"概念判断","范围":"未说明"}',
            0.01,
        )
        self.original.side_effect = None
        self.original.return_value = flow.outcome("A", "局部模型解释", "4B · 资料推理")
        result = flow.answer(
            {
                "q": "哪种修饰符用于声明 CUDA kernel？\nA. __global__\nB. __host__",
                "provider": "codex",
            },
            self.job,
        )
        self.assertEqual(result["pick"], "A")
        self.assertEqual(self.job.chain.last, "local")
        self.chat["codex"].assert_called_once()
        self.chat["deepseek"].assert_called_once()
        self.chat["antigravity"].assert_not_called()
        self.local_tags.assert_called_once()
        self.original.assert_called_once()
        self.assertEqual(self.original.call_args.args[2]["context"], "测试用课件")

    def test_invalid_schema_falls_back_and_respects_exact_keys(self):
        schema = {
            "required": ["字段"],
            "properties": {"字段": {"enum": ["已知", "未知"]}},
        }
        chain = routing.Chain(self.job, "codex")
        self.chat["codex"].side_effect = None
        self.chat["codex"].return_value = '{"字段":"已知","多余键":"不应接受"}'
        self.chat["deepseek"].side_effect = None
        self.chat["deepseek"].return_value = '{"字段":"不在枚举"}'
        self.local_tags.side_effect = None
        self.local_tags.return_value = ('{"字段":"已知"}', 0.0)
        self.assertEqual(chain.tag("约束提取", "测试题", schema), {"字段": "已知"})
        self.local_tags.assert_called_once_with("约束提取", "测试题", schema, 340)
        self.chat["antigravity"].assert_not_called()
        self.assertEqual(
            [e["provider"] for e in self.events if e.get("detail") == "返回内容未通过格式校验"],
            ["codex", "deepseek"],
        )

    def test_stop_during_provider_does_not_fall_back(self):
        chain = routing.Chain(self.job, "codex")
        self.job.chain = chain

        def user_stops(_conf, _system, _prompt, emit):
            self.job.cancel()
            emit({"partial": "不应出现在结果"})
            return "不应采用的结果"

        self.chat["codex"].side_effect = user_stops
        with self.assertRaises(rt.Stopped):
            flow.model_text(self.job, "系统提示", "测试题")
        self.cancel_cli["codex"].assert_called_once()
        self.chat["deepseek"].assert_not_called()
        self.local_text.assert_not_called()
        self.assertNotIn("不应出现", json.dumps(self.events, ensure_ascii=False))

    def test_rule_only_does_not_invoke_any_provider(self):
        for mode, route in (("rules", "auto"), ("model", "tools")):
            with self.subTest(mode=mode, route=route):
                result = flow.answer(
                    {
                        "q": "CUDA 的核函数如何声明？",
                        "mode": mode,
                        "route": route,
                        "provider": "codex",
                    },
                    self.job,
                )
                self.assertEqual(result["status"], "review")
                self.assertEqual(result["route"], "规则模式")
        for mocked in self.chat.values():
            mocked.assert_not_called()
        self.load.assert_not_called()
        self.local_tags.assert_not_called()
        self.local_text.assert_not_called()
        self.original.assert_not_called()

    def test_errors_and_provider_configuration_are_not_emitted(self):
        secret = "secret-only-for-test"
        chain = routing.Chain(self.job, "codex")
        self.job.chain = chain
        self.chat["codex"].side_effect = OSError("transport with " + secret)
        self.chat["deepseek"].side_effect = ValueError("invalid JSON " + secret)
        self.local_text.side_effect = None
        self.local_text.return_value = ("本地输出", "done")
        self.assertEqual(flow.model_text(self.job, "系统提示", "测试题"), ("本地输出", "done"))
        public = json.dumps({"history": chain.history, "events": self.events}, ensure_ascii=False)
        self.assertNotIn(secret, public)
        self.assertNotIn("invalid JSON", public)
        self.assertNotIn("transport with", public)
        self.assertNotIn("codex_enabled", public)


if __name__ == "__main__":
    unittest.main()
