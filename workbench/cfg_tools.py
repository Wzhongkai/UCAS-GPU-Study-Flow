"""Exact checks for small, explicit control-flow graphs. No inference of missing edges."""

import re

from kernel_tools import extract, require
from math_tools import result

NODE = r"[A-Za-z][A-Za-z0-9_]{0,23}"
ROW = rf"({NODE})->({NODE}(?:[,、]{NODE})*)"


def dominators(predecessors, entry):
    # Root stays fixed. Iterating predecessor intersections also handles loop headers.
    nodes = set(predecessors)
    dom = {n: ({n} if n == entry else nodes.copy()) for n in nodes}
    while True:
        changed = False
        for n in sorted(nodes - {entry}):
            require(predecessors[n])
            new = {n} | set.intersection(*(dom[p] for p in predecessors[n]))
            if dom[n] != new:
                changed = True
                dom[n] = new
        if not changed:
            return dom


def immediate(dom, node):
    strict = dom[node] - {node}
    candidates = [n for n in strict if strict <= dom[n]]
    require(len(candidates) == 1)
    return candidates[0]


def graph(raw):
    raw = re.sub(r"[ \t`]+", "", raw).replace("→", "->")
    entry = extract(r"(?:入口|起点)(?:节点|结点)?(?:为|是|=|:)?(" + NODE + ")", raw)
    exit_ = extract(r"(?:出口|终点)(?:节点|结点)?(?:为|是|=|:)?(" + NODE + ")", raw)
    require(
        entry != exit_ and not re.search("多入口|多个出口|省略|未列|未画|未给|部分边|另有|还有|反向边", raw)
    )
    edges = []
    for line in re.split(r"[;\n\r。]", raw):
        if "->" not in line:
            require(not re.search(r"[←↔⇒]|=>", line))
            continue
        if ":" in line:
            heading, line = line.rsplit(":", 1)
            require("->" not in heading and re.search("边|后继|关系|如下", heading))
        for row in re.split(r"[,、](?=" + NODE + "->)", line):
            m = re.fullmatch(ROW, row)
            require(m)
            edges.extend((m[1], v) for v in re.split("[,、]", m[2]))
    nodes = {v for edge in edges for v in edge}
    require(2 <= len(nodes) <= 64 and len(edges) <= 256 and len(edges) == len(set(edges)))
    pred = {n: set() for n in nodes}
    succ = {n: set() for n in nodes}
    for u, v in edges:
        succ[u].add(v)
        pred[v].add(u)
    for table, root in [(succ, entry), (pred, exit_)]:
        require(root in nodes)
        seen = set()
        todo = [root]
        while todo:
            n = todo.pop()
            if n not in seen:
                seen.add(n)
                todo.extend(table[n])
        require(seen == nodes)
    require(not succ[exit_] and not pred[entry])
    return edges, dominators(pred, entry), dominators(succ, exit_)


def solve(stem, shared, p):
    if not re.search(r"->|→", shared + stem):
        return
    # A static graph has no answer to a question about modified or missing edges.
    require(
        not re.search(
            r"不成立|不符合|不满足|错误|有误|排除|删除|删去|新增|添加|插入|移除|断开|重定向|颠倒", stem
        )
    )
    edges, dom, post = graph(shared + "\n" + stem)
    q = re.sub(r"\s+", "", stem)
    proof = f"图中有 {len(dom)} 个节点、{len(edges)} 条有向边。"
    if p and p["multiple"]:
        require(not p["selectFalse"] and not re.search("不正确|除外", q))
        checks = []
        for opt in p["options"]:
            text = re.sub(r"\s+", "", opt["text"]).strip("。;")
            m = re.fullmatch(rf"({NODE})(直接后支配|直接支配|后支配|支配)({NODE})", text)
            require(m and m[1] in dom and m[3] in dom)
            a, kind, b = m.groups()
            table = post if "后" in kind else dom
            if "直接" in kind:
                group = {immediate(table, b)}
            else:
                group = table[b]
            ok = a in group
            checks.append((opt["letter"], ok))
            proof += (
                f"\n{b} 的{kind}节点为 {{{', '.join(sorted(group))}}}，{text}{'成立' if ok else '不成立'}。"
            )
        return dict(result("cfg", "", proof), verdicts=checks)
    # Do not treat the first of several requested nodes as the whole answer.
    # A symbol and a Chinese name can refer to the same target.
    goals = {
        (node, fun.lower() == "ipdom")
        for fun, node in re.findall(rf"\b(ipdom|idom)\(({NODE})\)", q, re.I | re.ASCII)
    }
    goals.update(
        (node, kind == "后支配") for node, kind in re.findall(rf"({NODE})的直接(后?支配)(?:者|节点|结点)", q)
    )
    if goals:
        require(len(goals) == 1)
        require(not re.search("分别|依次|哪些|有几|多少|并求|以及|是否|除了|不等于|相同|不同|回边", q))
    if (
        re.search("有向边|控制流边|边数", q)
        and re.search("多少|几条|总数|边数", q)
        and not re.search("不计|排除|除去|不含|只计|忽略|删除|去掉|加上|回边|前向边|出边|入边", q)
    ):
        return result("cfg", len(edges), proof + "逐节点累加出度，分支的每个不同后继分别计数。", "条")
    if "回边" in q and "支配" in q and not re.search("深度优先|dfs|逆后序", q, re.I):
        back = [(u, v) for u, v in edges if v in dom[u]]
        if re.search("多少|几条|回边数", q):
            return result(
                "cfg", len(back), proof + f"边 u→v 是回边当且仅当 v 支配 u，满足条件的边为 {back}。", "条"
            )
        require(len(back) == 1)
        u, v = back[0]
        return dict(
            result("cfg", (u, v), proof + f"有向边 u→v 中要求 v 支配 u。逐边检验，仅 {u} → {v} 满足。"),
            kind="edge",
        )
    require(goals)
    target, reverse = goals.pop()
    table = post if reverse else dom
    label = "后支配" if reverse else "支配"
    node = immediate(table, target)
    proof += f"从{'出口沿反向边' if reverse else '入口沿正向边'}迭代求交。{target} 的严格{label}集合为 {{{', '.join(sorted(table[target] - {target}))}}}，最近者为 {node}。"
    return dict(result("cfg", node, proof), kind="node")
