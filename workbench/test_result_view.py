"""Presentation metadata must never change the answer being checked."""

import unittest

import app
import flow


class ResultViewTests(unittest.TestCase):
    def test_node_name_is_not_an_option_letter(self):
        q = "（单选）哪个节点？\nA\nB\nB\nC\nC\nA"
        result = flow.outcome("C", "经过的是节点 C。", "资料推理")
        view = app.with_display_options(result, q)
        self.assertEqual([o["text"] for o in view["displayOptions"]], ["B", "C", "A"])
        self.assertNotIn("displayOptions", result)
        self.assertEqual({k: view[k] for k in result}, result)

    def test_multiselect_preserves_order_and_code(self):
        q = "（多选）哪些条件成立？\nA. i < n\nB. i >= n\nC. j < m"
        view = app.with_display_options(flow.outcome("CA", "逐项判断。", "资料推理"), q)
        self.assertEqual(view["pick"], "CA")
        self.assertEqual([o["text"] for o in view["displayOptions"]], ["i < n", "i >= n", "j < m"])

    def test_manual_revision_uses_the_new_selection(self):
        q = "哪个结果？\nA. 0 B\nB. 4 B"
        revised = flow.revise({"q": q, "pick": "B", "proof": "重新核对单位。"})
        view = app.with_display_options(revised, q)
        self.assertEqual(view["route"], "人工修订")
        self.assertEqual(view["displayOptions"][1], {"letter": view["pick"], "text": "4 B"})

    def test_incomplete_or_unmatched_answers_keep_original_display(self):
        q = "哪个结果？\nA. 0\nB. 1"
        for status, pick, question in [
            ("done", "", q),
            ("review", "A", q),
            ("interrupted", "B", q),
            ("done", "C", q),
            ("done", "A", "没有选项"),
        ]:
            with self.subTest(status=status, pick=pick, q=question):
                result = flow.outcome(pick, "原说明", "资料推理", status=status)
                self.assertIs(app.with_display_options(result, question), result)
