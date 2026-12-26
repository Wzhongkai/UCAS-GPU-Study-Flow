"""Keep local extraction and retrieval in their original order across runtime changes."""

import unittest
from unittest.mock import Mock, patch

import flow
import local_runtime as rt


KERNEL = """模板实参 T=16。每个 float 占 4 B。
template<int T>
__global__ void tile(float *a) {
    __shared__ float u[T][T + 1], v[T][T + 2];
}"""
SIZE = "两个共享数组在一个块中合计占用多少字节？\nA. 2112\nB. 2048\nC. 2240\nD. 2176"
CONCEPT = "下列哪些描述不正确？（多选）\nA. 全局内存对所有线程可见\nB. 存储体是线程\nC. 每个线程持有整个块的共享内存"
SIMD = (
    "有 81 个满 warp。所有线程先执行 4 条公共指令，随后每束恰有 7 个线程继续。"
    "这些线程跨束重新打包后再执行 8 条指令。两阶段合计的 SIMD 利用率为多少（%）？"
    "\nA. 99.52\nB. 100\nC. 99.68\nD. 90.56"
)


class AutoModeTests(unittest.TestCase):
    def setUp(self):
        self.events = []
        self.job = rt.Job(self.record)
        # Force the second, independent solver or ordinary course reasoning.
        self.enterContext(patch.object(flow.et, "match", return_value=None))
        self.enterContext(patch.object(rt.Job, "complete", side_effect=AssertionError("model request")))
        self.tags = self.enterContext(
            patch.object(flow, "role_pass", return_value=({"主题": "存储层次", "所求": "字节数"}, None))
        )
        self.preview = self.enterContext(patch.object(flow.rag, "hybrid_find", return_value=[]))
        self.context = self.enterContext(
            patch.object(
                flow.server,
                "question_context",
                return_value={
                    "context": "含逐项证据的正式上下文",
                    "sources": [{"id": "course-test", "title": "存储层次", "body": "课件片段"}],
                },
            )
        )
        self.original = self.enterContext(
            patch.object(flow, "original_response", return_value=flow.outcome("BC", "核对", "资料推理"))
        )

        self.order = Mock()
        for name, fn in (
            ("extract", self.tags),
            ("preview", self.preview),
            ("context", self.context),
            ("answer", self.original),
        ):
            self.order.attach_mock(fn, name)

    def assert_steps(self, *names):
        self.assertEqual([call[0] for call in self.order.mock_calls], list(names))
        self.assertEqual([e["step"] for e in self.events_of("snapshot")], list(range(1, 9)))
        self.assertTrue(self.events_of("semantic")[0]["model"])
        self.assertIn("存储层次 字节数", self.preview.call_args.args[0])
        self.assertEqual(self.preview.call_args.kwargs, dict(course_only=True, top_k=16))

    def record(self, event):
        self.events.append(event)
        if event["event"] == "paused":
            self.job.control("next")

    def events_of(self, name):
        return [e for e in self.events if e["event"] == name]

    def test_kernel_without_direct_match_extracts_and_retrieves_before_solving(self):
        solve = self.enterContext(patch.object(flow.kernel_tools, "solve", wraps=flow.kernel_tools.solve))
        self.order.attach_mock(solve, "solve")
        result = flow.answer(dict(q=SIZE, shared=KERNEL), self.job)
        self.assertEqual((result["status"], result["pick"], result["value"]), ("done", "C", "2240 B"))
        self.assert_steps("extract", "preview", "solve")

    def test_non_unique_numeric_match_goes_to_review(self):
        result = flow.answer(dict(q=SIZE.replace("2176", "2240"), shared=KERNEL), self.job)
        self.assertEqual((result["status"], result["pick"]), ("review", ""))
        self.original.assert_not_called()

    def test_general_choice_extracts_then_retrieves_then_answers(self):
        result = flow.answer(dict(q=CONCEPT), self.job)
        self.assertEqual(result["pick"], "BC")
        self.assert_steps("extract", "preview", "context", "answer")
        self.context.assert_called_once_with(CONCEPT, 0, "", brief=False, max_refs=10)
        self.original.assert_called_once()
        self.assertIs(self.original.call_args.args[2], self.context.return_value)
        self.assertEqual(self.events_of("sources")[0]["items"][0]["id"], "course-test")
        self.assertEqual(self.events_of("snapshot")[3]["fields"]["notes"], "含逐项证据的正式上下文")

    def test_manual_mode_preserves_semantic_extraction_and_all_pauses(self):
        self.job.manual = True
        flow.answer(dict(q=CONCEPT), self.job)
        self.tags.assert_called_once()
        self.preview.assert_called_once()
        self.context.assert_called_once()
        self.assertTrue(self.events_of("semantic")[0]["model"])
        self.assertEqual([e["step"] for e in self.events_of("paused")], list(range(1, 8)))

    def test_explicit_search_keywords_are_preserved(self):
        self.preview.return_value = ["extra"]
        with patch.object(
            flow.search, "records", {"extra": dict(id="extra", title="附加", body="自定来源")}, create=True
        ):
            flow.answer(dict(q=CONCEPT, keywords="bank conflicts"), self.job)
        self.tags.assert_called_once()
        self.assertIn("bank conflicts", self.preview.call_args.args[0])
        ctx = self.original.call_args.args[2]["context"]
        self.assertEqual(ctx, "附加\n自定来源\n含逐项证据的正式上下文")

    def test_simd_conflict_is_not_silently_accepted(self):
        wrong = flow.math_tools.solve(flow.prepare(SIMD)["stem"], "")
        wrong["value"] += 1
        self.tags.return_value = ({"重组方式": "跨束重组"}, wrong)
        result = flow.answer(dict(q=SIMD), self.job)
        self.tags.assert_called_once()
        self.assertEqual((result["status"], result["route"], result["pick"]), ("review", "参数冲突", ""))
