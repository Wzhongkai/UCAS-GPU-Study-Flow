"""Reusable, option-free checks for short architecture questions."""

import re
import unicodedata

from access_tools import check_dense, check_grid, rectangle
from kernel_tools import extract, integer, require
from math_tools import ceil, result, warp_coordinates, warp_width
from warp_tools import shape_of


def dependencies(q, s, w):
    """Register read/write sets for two straight-line scalar assignments."""
    if not re.search(r"相关|依赖|冒险", q) or not re.search(r"r\d+=", s):
        return
    require(not re.search(r"内存|跨线程|不同线程|重命名|重排|乱序|重写|交换|消除|假设|忽略|同时执行", s))
    require(re.search(r"先.{1,100}(?:再|然后|随后|接着)|依次执行|按顺序", s))
    reg = r"r\d{1,4}"
    lines = re.findall(rf"({reg})=({reg}(?:[+\-*/](?:{reg}|\d+))*)", s)
    require(len(lines) == 2 and s.count("=") == 2)
    require("".join(re.findall(reg, s)) == "".join(re.findall(reg, "".join("".join(pair) for pair in lines))))
    (dst1, src1), (dst2, src2) = lines
    reads1, reads2 = set(re.findall(reg, src1)), set(re.findall(reg, src2))
    cases = {
        "RAW": ({dst1} & reads2, "先写后读，后一条需要前一条写出的值"),
        "WAR": (reads1 & {dst2}, "先读后写，后一条不能覆盖前一条尚未读取的值"),
        "WAW": ({dst1} & {dst2}, "两次写同一寄存器，必须保持写入顺序"),
    }
    found = [(key, regs, reason) for key, (regs, reason) in cases.items() if regs]
    require(len(found) == 1)
    kind, regs, reason = found[0]
    name = next(iter(regs)).upper()
    return dict(
        result(
            "reg-deps",
            kind,
            f"共同寄存器为 {name}。{reason}。缩写按后一个操作 / After / 前一个操作排列，得到 {kind}。",
        ),
        kind="node",
    )


def block_boundary(s):
    if not re.search("右下角|末行.{0,2}末列", s) or not re.search("图像|像素", s):
        return
    require(re.search("向上取整|最小覆盖|分别进位|向上进位", s))
    require(re.search("每个?线程(?:负责|对应|处理|计算)?[一1]个像素|一线程一像素", s))
    require(not re.search("y最快|跨步|重排|偏移|带halo|卷积|转置|步长|提前退出", s))
    check_grid(s)
    w = warp_width(s)
    width, height = rectangle(s)
    bx, by, bz = shape_of(s)
    require(w and bz == 1)
    x = (width - 1) % bx + 1
    y = (height - 1) % by + 1
    counts = []
    for i in range(ceil(bx * by, w)):
        coords = warp_coordinates((bx, by, 1), i, w)
        counts.append((sum(a < x and b < y for a, b, _ in coords), len(coords)))
    mixed = sum(0 < a < n for a, n in counts)
    participated = sum(a > 0 for a, n in counts)
    return result(
        "corner",
        None,
        f"右下角块覆盖有效宽 {x}、有效高 {y}，有效 {x * y} 个线程，越界 {bx * by - x * y} 个。按 x 最快、每 {w} 线程一束，"
        f"该块共有 {len(counts)} 束，至少有一个有效线程的有 {participated} 束，同时有有效和越界线程的有 {mixed} 束。",
    )


def reduction_axis(s):
    if not re.search("矩阵乘|gemm|matmul", s) or not re.search(r"k(?:维|方向|长度)?(?:为|=|是)\d+", s):
        return
    require(re.search(r"越界|超界|补零|补齐|填充", s) and re.search("每轮|分块|每次", s))
    require(not re.search("起点为|从[1一]开始|跳过|步长|反向|转置|向下取整|不填充|不补零", s))
    check_dense(s)
    k = integer(r"k(?:维|方向|长度)?(?:为|=|是)(\d+)", s)
    step = integer(r"(?:块宽|分块宽度|每轮(?:均)?(?:执行|处理)|tile_k)(?:为|=|是)?(\d+)", s)
    require(min(k, step) > 0)
    rounds = ceil(k, step)
    start = (rounds - 1) * step
    last = k - start
    return result(
        "matmul",
        None,
        f"下标从 0 起，真实 k 为 0～{k - 1}。每块沿 K 维处理 {step} 项，需 {rounds} 轮才能全部覆盖。"
        f"最后一轮从 k={start} 开始，有 {last} 个真实值、{step - last} 个补齐位置。",
    )


def row_access(s):
    if "dram" not in s or "bank" not in s or "读请求" not in s:
        return
    require(re.search("同一(?:个)?(?:dram)?bank|单(?:个)?(?:dram)?bank", s))
    require(re.search("初始(?:为|时)?关闭|初始无打开行|初始行关闭", s))
    require(re.search("保持打开|开页|保留已打开行|保持已打开的?行", s))
    require(not re.search("写请求|自动关闭|交错|不同bank|关页|依赖前一请求", s))
    names = extract(r"(?:目标行|行号|访问行)(?:依次|序列)?(?:是|为|:|=)([a-z0-9_]+(?:[,、][a-z0-9_]+)+)", s)
    rows = re.split("[,、]", names)
    n = integer(r"(\d+)个.{0,18}读请求", s)
    require(len(rows) == n and n <= 64)
    activations = 1 + sum(a != b for a, b in zip(rows, rows[1:], strict=False))
    facts = f"行缓冲初始关闭。按给定顺序，首个请求及每次换行都要激活，共 {activations} 次行激活、{n - activations} 次行命中。"
    if (
        re.search("可(?:以)?重排|允许重排", s)
        and "独立" in s
        and "均已到达" in s
        and not re.search("不能|不允许|不可|禁止|不独立", s)
    ):
        groups = len(set(rows))
        facts += f"若把同一行的独立请求连续服务，需要 {groups} 次激活、{n - groups} 次行命中。减少总换行次数不保证每个请求都更早完成。"
    return result("dram-row", None, facts)


def evidence(stem, shared):
    """Return calculated intermediate facts only. The model still judges all claims."""
    s = re.sub(r"[\s`]+", "", unicodedata.normalize("NFKC", stem + "\n" + shared).lower()).replace("×", "x")
    if len(s) > 4800 or re.search(
        r"__global__|<<<|改为|变为|假若|未知|不确定|另有|省略|从1编号|第一个下标为1|\d{10,}|\d+\.\d+", s
    ):
        return
    try:
        for fn in (block_boundary, reduction_axis, row_access):
            fact = fn(s)
            if fact:
                return fact
    except (ValueError, KeyError, ArithmeticError):
        return
