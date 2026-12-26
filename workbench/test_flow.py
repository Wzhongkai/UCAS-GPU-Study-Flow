"""Exercise step boundaries, revisions and token transport without GPU or weights."""

import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

import flow
import local_runtime as rt

Q = (
    "有 81 个满 warp。所有线程先执行 4 条公共指令，随后每束恰有 7 个线程继续。"
    "这些线程跨束重新打包后再执行 8 条指令。两阶段合计的 SIMD 利用率为多少（%）？"
    "\nA\n99.52\nB\n100\nC\n99.68\nD\n90.56"
)


class FlowTests(unittest.TestCase):
    def test_manual_and_automatic_are_equivalent(self):
        trace = []

        def send(e):
            trace.append(e)
            if e["event"] == "paused":
                job.control("next")

        job = rt.Job(send)
        job.manual = True
        result = flow.answer({"q": Q, "mode": "rules"}, job)
        snaps = [e for e in trace if e["event"] == "snapshot"]
        self.assertEqual([e["step"] for e in snaps], list(range(1, 9)))
        self.assertEqual([e["step"] for e in trace if e["event"] == "paused"], list(range(1, 8)))
        self.assertIn("A. 99.52", snaps[0]["fields"]["q"])
        self.assertTrue(all(e["fields"]["value"] == "99.52%" for e in snaps[5:]))
        self.assertEqual(result["pick"], "A")
        new = flow.answer({"q": Q.replace("81", "64"), "mode": "rules"}, rt.Job(lambda e: None))
        self.assertEqual((new["pick"], new["value"]), ("B", "100%"))

    def test_no_model_for_tools_only(self):
        with (
            patch.object(rt.Job, "tag", side_effect=AssertionError),
            patch.object(flow.rag, "hybrid_find", side_effect=AssertionError),
        ):
            result = flow.answer({"q": Q, "mode": "model", "route": "tools"}, rt.Job(lambda e: None))
        self.assertEqual(result["pick"], "A")

    def test_preserve_original_option_signs(self):
        s = "（多选）对称？\nA. [−1,0,1]\nB. [1,0,1]"
        self.assertEqual(flow.prepare(s)["q"], s)
        self.assertTrue(flow.prepare(s)["p"]["multiple"])

    def test_manual_rebinding(self):
        self.assertEqual(
            flow.revise(dict(q=Q, original="99.52%", value="99.68%", rebind=True))["pick"], "C"
        )
        for invalid in ("E", "AA", "AB"):
            with self.assertRaises(ValueError):
                flow.revise(dict(q=Q, pick=invalid))
        with self.assertRaises(ValueError):
            flow.revise(dict(q=Q, original="99.52%", value="90 B", rebind=True))
        self.assertEqual(flow.revise(dict(q=Q, value="99.69%", rebind=True))["status"], "review")
        self.assertEqual(
            flow.revise(dict(q=Q.replace("99.52", "100"), value="100%", rebind=True))["status"], "review"
        )

    def test_unsupported_units_and_rounding(self):
        self.assertIsNone(flow.normalize_data({"unit": "b"}, {"stem": "结果多少 GiB？"}))
        self.assertIsNotNone(flow.normalize_data({"unit": ""}, {"stem": "矩阵 B 有多少列？"}))
        result = flow.answer(
            {"q": Q.replace("多少", "多少，向下取整"), "mode": "rules"}, rt.Job(lambda e: None)
        )
        self.assertEqual(result["status"], "review")

    def test_cancel_paused_job(self):
        job = rt.Job(lambda e: job.cancel() if e["event"] == "paused" else None)
        job.manual = True
        with self.assertRaises(rt.Stopped):
            flow.answer({"q": Q, "mode": "rules"}, job)

    def test_pause_closes_inference_and_resumes_prefix(self):
        calls = []
        closed = threading.Event()

        class Stub(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                calls.append(data["prompt"])
                self.send_response(200)
                self.end_headers()
                first = len(calls) == 1
                payload = {"content": "甲" if first else "乙", "stop": not first}
                self.wfile.write(b"data: " + json.dumps(payload).encode() + b"\n")
                self.wfile.flush()
                if first:
                    self.connection.settimeout(3)
                    if self.connection.recv(1) == b"":
                        closed.set()

        def emit(e):
            if e["event"] == "delta" and e["text"] == "甲":
                job.control("pause")
            elif e["event"] == "paused":
                self.assertTrue(closed.wait(2))
                job.control("all")

        job = rt.Job(emit)
        with (
            ThreadingHTTPServer(("127.0.0.1", 0), Stub) as httpd,
            patch.object(rt.engine, "port", httpd.server_port),
            patch.object(rt.engine, "call", return_value={"tokens": [1, 2]}),
        ):
            worker = threading.Thread(target=httpd.serve_forever, daemon=True)
            worker.start()
            try:
                self.assertEqual(job.complete("原题", 512), ("甲乙", "done"))
                self.assertEqual(calls, ["原题", "原题甲"])
            finally:
                httpd.shutdown()
                worker.join(3)


if __name__ == "__main__":
    unittest.main()
