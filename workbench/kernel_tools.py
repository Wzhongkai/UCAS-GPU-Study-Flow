"""Static recognizers for bounded CUDA exercise fragments."""

import ast
import itertools
import re
import unicodedata
from collections import Counter
from fractions import Fraction
from math import prod

I = r"[A-Za-z_][A-Za-z0-9_]*"
SIZES = {"int": 4, "float": 4, "double": 8, "short": 2, "char": 1, "half": 2}


def require(p):
    if not p:
        raise ValueError("Unsupported or inconsistent fragment")


def expr(text, env):
    """Read a restricted integer expression without executing source code."""
    require(len(text) <= 120)

    def visit(node):
        if isinstance(node, ast.Constant) and type(node.value) is int:
            value = node.value
        elif isinstance(node, ast.Name):
            value = env[node.id]
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            value = -visit(node.operand)
        elif isinstance(node, ast.BinOp):
            a, b = visit(node.left), visit(node.right)
            match node.op:
                case ast.Add():
                    value = a + b
                case ast.Sub():
                    value = a - b
                case ast.Mult():
                    value = a * b
                case ast.BitAnd():
                    value = a & b
                case ast.Div() | ast.Mod():
                    quotient = (abs(a) // abs(b)) * (-1 if (a < 0) != (b < 0) else 1)
                    value = quotient if isinstance(node.op, ast.Div) else a - quotient * b
                case _:
                    raise ValueError("Unsupported operator")
        else:
            raise ValueError("Unsupported expression")
        require(abs(value) <= 10**12)
        return value

    return visit(ast.parse(text, mode="eval").body)


def extract(pattern, text):
    found = set(re.findall(pattern, text))
    if len(found) != 1:
        raise ValueError("Missing or conflicting facts")
    return found.pop()


def integer(pattern, text):
    return int(extract(pattern, text))


def result(method, value, proof, unit=""):
    return {"method": "kernel-" + method, "value": value, "proof": proof, "unit": unit}


def blocks(text):
    b = integer(r"(?:块内有|一维块(?:含|有)|单块启动|一个含|每块)(\d+)个?线程", text)
    require(1 <= b <= 1024)
    return b


def warp(text):
    w = set(
        map(
            int,
            re.findall(r"warp(?:大小|宽度|宽|为|=)(?:为)?(\d+)", text, re.IGNORECASE),
        )
    )
    require(len(w) <= 1)
    n = next(iter(w), 32)
    require(1 <= n <= 128)
    return n


def declarations(code, env):
    out = {}
    matches = re.findall(r"(?<!extern)__shared__(int|float|double|short|char|half)([^;]+);", code)
    require(len(matches) == code.count("__shared__"))
    for dtype, decl in matches:
        for component in decl.split(","):
            m = re.fullmatch(rf"({I})((?:\[[^\]]+\])+)", component)
            require(m)
            name, dims = m.groups()
            ds = [expr(e, env) for e in re.findall(r"\[([^\]]+)\]", dims)]
            require(name not in out and all(0 < d <= 1000000 for d in ds))
            out[name] = (ds, SIZES[dtype])
    return out


def entry_prelude(code, match):
    """Require an unconditional path from one kernel entry to the recognized fragment."""
    require(code.count("__global__") == 1)
    prefix = re.match(rf"__global__void{I}\([^{{}}]*?\)\{{", code)
    require(prefix and prefix.end() <= match.start())
    return code[prefix.end() : match.start()]


def reduction(q, c, t, e):
    m = re.search(
        rf"int({I})=({I});while\(\1>1\){{int({I})=\(\1\+1\)/2;if\(({I})<\1-\3\)({I})\[\4\]\+=\5\[\4\+\3\];__syncthreads\(\);\1=\3;}}",
        c,
    )
    require(m)
    _live, length, _keep, lane, buf = m.groups()
    prefix = entry_prelude(c, m)
    require(
        re.fullmatch(
            rf"__shared__int{buf}\[(\d+)\];int{lane}=threadIdx\.x;"
            rf"(?:{buf}\[{lane}\]=\({lane}<{length}\)\?{I}\[{lane}\]:0;__syncthreads\(\);)?",
            prefix,
        )
    )
    b, w = blocks(t), warp(t)
    require(integer(rf"__shared__int{buf}\[(\d+)\];", prefix) >= b)
    n = e[length]
    require(1 <= n <= b and q.count("+=") <= 1)
    active = []
    mixed = []
    while n > 1:
        a = n // 2
        active.append(a)
        mixed.append(int(a % w != 0 and a < b and a // w * w < a < min((a // w + 1) * w, b)))
        n = (n + 1) // 2
    if "分歧" in q and re.search("各轮|每轮", q):
        return result(
            "reduction",
            sum(mixed),
            "逐轮有效线程为 "
            + "、".join(map(str, active))
            + "，逐轮分歧束数为 "
            + "、".join(map(str, mixed))
            + "。",
        )
    r = integer(r"第(\d+)轮", q)
    require(1 <= r <= len(active) and "线程" in q and f"{buf}[{lane}]+=" in q)
    return result(
        "reduction",
        active[r - 1],
        f"每轮活跃数依次为 {active}，第 {r} 轮执行加法 {active[r - 1]} 次。",
    )


def spaced(q, c, t, e):
    m = re.search(
        rf"int({I})=threadIdx.x;if\(\1>=({I})\)return;int({I})=0;for\(int({I})=0;\4<=2\*({I});\+\+\4\){{int({I})=\1\+\(\4-\5\)\*({I});if\(\6>=0&&\6<\2\)\3\+=({I})\[\6\]\*({I})\[\4\];}}({I})\[\1\]=\3;",
        c,
    )
    require(m and not entry_prelude(c, m))
    _, length, _, _, radius, _, step, src, kernel, out = m.groups()
    i = integer(rf"{re.escape(out)}\[(\d+)\]", q)
    require(
        re.search("值|结果", q)
        and 0 <= i < min(e[length], blocks(t))
        and 0 < e[step]
        and 0 <= e[radius] <= 2048
    )

    def arr(name):
        return list(
            map(
                int,
                extract(rf"(?<![A-Za-z0-9_]){name}=\[(-?\d+(?:,-?\d+)*)\]", t).split(","),
            )
        )

    a, b = arr(src), arr(kernel)
    require(len(a) == e[length] and len(b) == 2 * e[radius] + 1)
    pairs = [(a[j], v) for k, v in enumerate(b) if 0 <= (j := i + (k - e[radius]) * e[step]) < len(a)]
    value = sum(x * y for x, y in pairs)
    return result(
        "spaced-convolution",
        value,
        (" + ".join(f"{x}×{y}" for x, y in pairs) or "0") + f" = {value}，已跳过越界下标。",
    )


def paths(q, c, t, e):
    require(re.search(r"掩码.*(?:位为1|置位|活跃)", q))
    m = re.search(
        rf"int({I})=threadIdx\.x;int({I})=(?:[+-]?\d+|{I}\[\1\]);"
        rf"if\(\1>=(\d+)&&\1<(\d+)\){{\2\+=[+-]?\d+;"
        rf"if\(\1%(\d+)==(\d+)\)\2\*=[+-]?\d+;",
        c,
    )
    require(m and not entry_prelude(c, m))
    lane, value, lo, hi, mod, r = m.groups()
    require(lane != value)
    lo, hi, mod, r = map(int, (lo, hi, mod, r))
    lanes = [j for j in range(blocks(t)) if lo <= j < hi and j % mod == r]
    return result(
        "nested-branch",
        len(lanes),
        f"同时满足 {lo} ≤ lane < {hi} 和 lane % {mod} = {r} 的线程为 {lanes}。",
    )


def shared_bytes(q, c, t, e):
    require(
        re.search(r"(?:共享数组|共享内存).*?(?:合计|总|一共).*?(?:字节|B)", q)
        or re.search(r"共享数组.*?占用(?:多少|几)(?:字节|B)", q)
    )
    require(c.count("__global__") == 1 and "extern__shared__" not in c)
    ds = declarations(c, e)
    require(ds)
    total = sum(prod(d) * b for d, b in ds.values())
    return result(
        "static-allocation",
        total,
        " + ".join(f"{name} 含 {prod(d)} 项，每项 {b} B" for name, (d, b) in ds.items())
        + f"，合计 {total} B。",
        "b",
    )


def slots(q, c, t, e):
    require("平均" in q and "读取次数" in q and "分配单元" in q)
    m = re.search(
        rf"if\(({I})>=({I})&&\1<({I})-\2&&({I})>=({I})&&\4<({I})-\5\){{[^{{}}]*for\(int({I})=-\5;\7<=\5;\+\+\7\)for\(int({I})=-\2;\8<=\2;\+\+\8\){I}\+=({I})\[\4\+\7\]\[\1\+\8\]\*",
        c,
    )
    require(m)
    x, rx, width, y, ry, height, _, _, name = m.groups()
    require(re.search(rf"int{x}=threadIdx.x[;,]", c) and re.search(rf"(?:int|,){y}=threadIdx.y;", c))
    w, h, rx, ry = e[width], e[height], e[rx], e[ry]
    dims, _ = declarations(c, e)[name]
    bx, by = map(int, extract(r"线程块(?:为|是)\((\d+),(\d+)\)", t))
    require(
        len(dims) == 2
        and dims[0] == h
        and dims[1] >= w
        and (bx, by) == (w, h)
        and min(rx, ry) >= 0
        and w >= 2 * rx
        and h >= 2 * ry
    )
    outputs = (w - 2 * rx) * (h - 2 * ry)
    window = (2 * rx + 1) * (2 * ry + 1)
    return result(
        "convolution-reuse",
        Fraction(outputs * window, prod(dims)),
        f"{outputs} 个输出各读取 {window} 次，除以 {prod(dims)} 个分配单元。",
    )


def transpose(q, c, t, e):
    banks = integer(r"(\d+)个bank", t)
    base = integer(r"(?:首地址|起点)在bank(\d+)", t)
    w = warp(t)
    bx, by = map(int, extract(r"\((\d+),(\d+)\)的线程块", t))
    require(
        0 < banks <= 128
        and 0 <= base < banks
        and bx == w
        and 1 <= by <= 1024 // w
        and "每个float对应一个字" in t
    )
    x = extract(rf"int({I})=threadIdx.x", c)
    y = extract(rf"(?:int|,)({I})=threadIdx.y", c)
    lane_y = integer(r"threadIdx\.y=(\d+)", t)
    require(0 <= lane_y < by)
    if "改为" in q or "改成" in q:
        sym, v = extract(rf"(?:将|把)({I})(?:改为|改成)(\d+)", q)
        require(sym in e)
        e = {**e, sym: int(v)}
    write = "写入" in q
    require(write != ("读取" in q))
    candidates = []
    for m in re.finditer(
        rf"for\(int({I})={y};\1<({I});\1\+=blockDim.y\)for\(int({I})={x};\3<({I});\3\+=blockDim.x\)(?:({I})\[\1\]\[\3\]=|{I}\[[^]]+\]=({I})\[\3\]\[\1\];)",
        c,
    ):
        if m.group(5 if write else 6):
            candidates.append(m.groups())
    require(len(candidates) == 1)
    outer, ol, inner, il, lhs, rhs = candidates[0]
    ds, n = declarations(c, e)[lhs or rhs]
    require(n == 4 and len(ds) == 2)
    oe = extract(rf"{outer}=([-+A-Za-z_0-9]+)", q)
    ie = extract(rf"{inner}=([-+A-Za-z_0-9]+)", q)
    addresses = []
    for lane in range(w):
        i, j = expr(oe, {**e, x: lane, y: lane_y}), expr(ie, {**e, x: lane, y: lane_y})
        require(
            lane_y <= i < e[ol] and (i - lane_y) % by == 0 and lane <= j < e[il] and (j - lane) % bx == 0
        )
        row, col = (i, j) if write else (j, i)
        require(0 <= row < ds[0] and 0 <= col < ds[1])
        addresses.append(row * ds[1] + col)
    if re.search("相邻.*字节", q):
        delta = {abs(a - b) * n for a, b in itertools.pairwise(addresses)}
        require(len(delta) == 1)
        return result(
            "shared-stride",
            delta.pop(),
            f"行跨度 {ds[1]} 个字，相邻 lane 字下标为 {addresses[:2]}，每字 {n} B。",
            "b",
        )
    if re.search("几路冲突|冲突路数", q):
        g = Counter((v + base) % banks for v in set(addresses))
        return result(
            "bank-conflict",
            max(g.values()),
            f"对 {len(set(addresses))} 个不同地址按字下标模 {banks} 分组，最多 {max(g.values())} 个落在同一 bank。",
        )
    i = integer(r"lane(\d+)(?!\d)", q)
    require(i < w and "bank" in q)
    return result(
        "bank-index",
        (addresses[i] + base) % banks,
        f"lane {i} 的字下标为 {addresses[i]}，加起始 bank {base} 后对 {banks} 取模。",
    )


def coverage(q, c, t, e):
    require(
        re.search("启动.*(?:多少|几个).*块", q)
        and re.search("覆盖整个长度", t)
        and "从下标0开始" in t
        and "不平移" in t
    )
    a, count = extract(rf"int({I})=(\d+)\*blockIdx.x\*blockDim.x\+threadIdx.x;", c)
    b = extract(rf"int({I})={a}\+blockDim.x;", c)
    require(int(count) == 2)
    hi = extract(rf"if\((?:{I}<={a}&&)?{a}<({I})\)", c)
    require(re.search(rf"if\((?:{I}<={b}&&)?{b}<{hi}\)", c) and e[hi] > 0)
    per = 2 * blocks(t)
    return result(
        "paired-coverage",
        (e[hi] + per - 1) // per,
        f"每块覆盖 {per} 项，从 0 覆盖 {e[hi]} 项，向上取整得到块数。",
    )


def residency(q, c, t, e):
    require(
        re.search(r"驻留.*(?:warp|线程束)", q, re.IGNORECASE)
        and "忽略资源分配粒度" in t
        and "最小连续区域" in t
    )
    dtype, pool = extract(rf"extern__shared__({'|'.join(SIZES)})({I})\[\];", c)
    lane = extract(rf"int({I})=threadIdx.x;", c)
    ptr, prefix, step = extract(rf"{dtype}\*({I})={pool}\+(\d+)\+{lane}\*(\d+);", c)
    prefix, step = int(prefix), int(step)
    extract(rf"for\(int({I})=0;\1<{step};\+\+\1\){ptr}\[\1\]=", c)
    require(
        re.search(rf"if\({lane}<{prefix}\){pool}\[{lane}\]=", c)
        and re.search(rf"{pool}\[{lane}%{prefix}\]\*{ptr}\[{step - 1}\]", c)
    )
    cap, regs, k, threads, warps = map(
        int,
        extract(
            r"(\d+)KiB共享内存、(\d+)个寄存器,最多同时驻留(\d+)块、(\d+)个线程和(\d+)个warp",
            t,
        ),
    )
    b, w = blocks(t), warp(t)
    per_w = (b + w - 1) // w
    per_r = b * integer(r"每线程(?:实际)?(?:占用|使用)(\d+)个寄存器", t)
    per_m = SIZES[dtype] * (prefix + b * step)
    limits = [k, threads // b, warps // per_w, regs // per_r, cap * 1024 // per_m]
    return result(
        "dynamic-residency",
        min(limits) * per_w,
        f"每块 {per_w} 束、{per_r} 个寄存器和 {per_m} B 共享内存。各资源允许块数为 {limits}，取最小值乘每块束数。",
    )


def child(q, c, t, e):
    n, b = map(int, extract(r"父网格启动(\d+)个一维块,每块(\d+)个线程", t))
    require(0 < n and 1 <= b <= 1024 and "所有启动均成功" in t)
    m = re.search(
        rf"int({I})=blockIdx.x\*blockDim.x\+threadIdx.x;if\(\1<({I})\){{int({I})=\(\1%2==0\)\?({I}):({I});int({I})=\(\3\+(\d+)\)/(\d+);({I})<<<\6,(\d+)>>>\([^;]+,\3\);",
        c,
    )
    require(m)
    _, jobs, length, ev, od, _, add, div, func, child_b = m.groups()
    d = int(div)
    require(
        1 <= d <= 1024
        and int(add) == d - 1
        and int(child_b) == d
        and min(e[ev], e[od]) > 0
        and e[jobs] >= 0
    )
    fired = min(n * b, e[jobs])
    nums = Counter()
    nums[e[ev]] += (fired + 1) // 2
    nums[e[od]] += fired // 2
    if re.search("启动几次|启动多少次", q):
        require(func in q)
        target = integer(rf"{length}(?:等于|为|=)(\d+)", q)
        return result(
            "child-launch-count",
            nums[target],
            f"{fired} 个有效父线程，按奇偶汇总子网格任务长度和启动数 {dict(nums)}。",
        )
    require(re.search("几个子线程块|多少(?:个)?子线程块", q))
    counts = [f"{k}×ceil({v}/{d})" for v, k in nums.items()]
    return result(
        "child-block-count",
        sum(k * ((v + d - 1) // d) for v, k in nums.items()),
        " + ".join(counts) + " 个子块。",
    )


def solve(stem, shared):
    """Return an exact result for recognized code and question combinations."""
    if not stem or not shared or len(stem) + len(shared) > 24000:
        return None
    clean = unicodedata.normalize("NFKC", shared)
    if "__global__" not in clean:
        return None
    t, c = clean.split("__global__", 1)
    c = "__global__" + c
    q = re.sub(r"\s+", "", unicodedata.normalize("NFKC", stem)).strip("。?")
    if re.search(r"(?:若|假设|改为|改成|删除|换为|不正确|错误的是|不包括)", q) and not re.match(
        rf"若只将{I}(?:改为|改成)\d+[,、]", q
    ):
        return None
    if re.search(r"#[a-z]+", c, re.IGNORECASE):
        return None
    c = re.sub(r"\s+", "", re.sub(r"/\*.*?\*/|//[^\n]*", "", c, flags=re.DOTALL))
    t = re.sub(r"\s+", "", t)
    items = re.findall(rf"(?<![A-Za-z0-9_])({I})=(\d+)(?![\d.])", t)
    distinct = {}
    for name, val in items:
        distinct.setdefault(name, set()).add(int(val))
    env = {name: next(iter(vals)) for name, vals in distinct.items() if len(vals) == 1}
    overrides = re.match(rf"若只将{I}(?:改为|改成)\d+[,、]", q)
    methods = (
        shared_bytes,
        reduction,
        spaced,
        paths,
        slots,
        transpose,
        coverage,
        residency,
        child,
    )
    for method in (transpose,) if overrides else methods:
        try:
            answer = method(q, c, t, env)
            if answer:
                return answer
        except (
            ValueError,
            SyntaxError,
            KeyError,
            TypeError,
            ZeroDivisionError,
            OverflowError,
        ):
            continue
    return None
