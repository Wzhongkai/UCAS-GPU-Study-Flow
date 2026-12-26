"""Run JSONL questions against a running loopback GPU Flow instance. Score only AFTER completion."""

import argparse
import http.client
import json
import uuid
from collections import Counter
from pathlib import Path


def solve(row, port, mode):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=900)
    payload = {
        "provider": "local",
        "id": uuid.uuid4().hex,
        "q": row["q"],
        "shared": row.get("shared_ctx", ""),
        "mode": mode,
    }
    try:
        conn.request(
            "POST",
            "/solve",
            json.dumps(payload, ensure_ascii=False).encode(),
            {"X-Flow": "local", "Content-Type": "application/json"},
        )
        stream = conn.getresponse()
        if stream.status != 200:
            raise RuntimeError(stream.read().decode())
        model = False
        for raw in stream:
            ev = json.loads(raw)
            if ev["event"] == "semantic":
                model = ev["model"]
            if ev["event"] == "error":
                raise RuntimeError(ev["error"])
            if ev["event"] == "result":
                return dict(
                    id=row["id"],
                    suite=row.get("suite", ""),
                    type=row.get("type", ""),
                    model_extract=model,
                    pred=ev["pick"] if ev["status"] == "done" else "",
                    **{k: ev[k] for k in ("status", "proof", "elapsed", "route", "value")},
                )
    finally:
        conn.close()
    raise RuntimeError("任务中断，未取得结果。")


def read(path):
    return [json.loads(l) for l in path.read_text("utf-8-sig").splitlines() if l.strip()]


def grade(rows, gold):
    assert len(gold) == len(rows) == len(set(r["id"] for r in rows))

    def canonical(s):
        return "".join(sorted(set(s.strip().upper())))

    for s in (
        ["全部"]
        + sorted(set(r["suite"] for r in rows if r["suite"]))
        + sorted(set(r["type"] for r in rows if r["type"]))
    ):
        sub = [r for r in rows if s in ("全部", r["suite"], r["type"])]
        correct = sum(bool(r["pred"]) and canonical(r["pred"]) == canonical(gold[r["id"]]) for r in sub)
        print(
            s, f"{correct}/{len(sub)} ({correct / len(sub):.2%})", "未选", sum(not r["pred"] for r in sub)
        )
    print(Counter(r["route"] for r in rows))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--answers", type=Path)
    ap.add_argument("--port", type=int, default=17651)
    ap.add_argument("--mode", choices=["auto", "model", "rules"], default="auto")
    ap.add_argument("--resume", action="store_true")
    opts = ap.parse_args()
    rows = read(opts.input)
    if len(set(x["id"] for x in rows)) != len(rows):
        raise ValueError("题号重复")
    done = read(opts.output) if opts.resume and opts.output.exists() else []
    if [x["id"] for x in done] != [r["id"] for r in rows[: len(done)]]:
        raise ValueError("已有结果顺序与输入不一致")
    with opts.output.open("a" if opts.resume else "x", encoding="utf8") as f:
        for i, row in enumerate(rows[len(done) :], len(done) + 1):
            got = solve(row, opts.port, opts.mode)
            f.write(json.dumps(got, ensure_ascii=False) + "\n")
            f.flush()
            done.append(got)
            print(f"{i}/{len(rows)}", got["id"], got["route"], got["pred"], got["elapsed"], flush=True)
    if opts.answers:
        grade(done, json.loads(opts.answers.read_text("utf-8-sig")))


if __name__ == "__main__":
    main()
