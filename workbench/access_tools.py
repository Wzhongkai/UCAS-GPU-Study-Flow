"""Verify tiled loads and explicitly specified scalar memory accesses."""

import re
from collections import Counter
from fractions import Fraction

from kernel_tools import SIZES, expr, extract, integer, require
from math_tools import result
from warp_tools import check_layout, check_polarity, shape_of


PAIR = r"(宽|高)(?:度)?(?:为|是|=|:)?(\d+)(?:[,、]|和|且)?(宽|高)(?:度)?(?:为|是|=|:)?(\d+)"


def rectangle(s):
    """Read a pair of labeled sides as one fact. Do not mix dimensions of different objects."""
    a, x, b, y = extract(PAIR, s)
    require(a != b and min(int(x), int(y)) > 0)
    return (int(x), int(y)) if a == "宽" else (int(y), int(x))


def tile_window(s):
    role = r"(?:卷积核|窗口|掩码|滤波器|核)(?:的|为|:)?"
    explicit = role + PAIR
    if re.search(explicit, s):
        windows = {rectangle(m[0]) for m in re.finditer(explicit, s)}
        require(len(windows) == 1 and not re.search(r"\d+x\d+(?:的)?(?:卷积核|窗口|核)", s))
        kernel = windows.pop()
        return rectangle(re.sub(explicit, "", s)), kernel
    kw, kh = map(int, extract(r"(\d+)x(\d+)(?:的)?(?:卷积核|窗口|核)", s))
    require(kw > 0 and kh > 0)
    if kw != kh:
        require("宽x高" in s or "高x宽" in s)
        require(not ("宽x高" in s and "高x宽" in s))
        if "高x宽" in s:
            kw, kh = kh, kw
    return rectangle(s), (kw, kh)


def check_grid(s):
    """Minimal coverage is invalid after an offset, padding or extra blocks."""
    check_layout(s)
    require(
        not re.search(
            r"偏移|平移|错开|扩展网格|附加|额外|多出|追加|增[大加]|加上|(?:再|多|另)加|"
            r"(?:不是|非|并非)最小|向下取整|步长|多[行列]|多个像素|转置",
            s,
        )
    )


def check_dense(s):
    require(not re.search(r"对角|三角|稀疏|跳过|省略|掩码|裁剪|剪枝|非零|只算|仅计算|只计算|只更新", s))


def corner(q, s, w):
    if not re.search(
        "右下角|角块|最后一(?:个)?(?:线程)?块|末块|(?:末行|最后一行)(?:和|、|与)?(?:末列|最后一列)|(?:末列|最后一列)(?:和|、|与)?(?:末行|最后一行)",
        q,
    ) or not re.search(r"有效|无效|越界", q):
        return
    require(
        re.search("向上取整|最小.{0,6}覆盖|最少.{0,6}覆盖", s)
        and re.search(r"(?:每个?|[一1]个?)线程(?:只)?(?:对应|处理|负责|计算)[一1]个?像素|一线程一像素", s)
    )
    require(not re.search("分歧|发散|warp|百分|比例|填充|偏移|步长|多个像素", q))
    check_grid(s)
    check_polarity(q)
    width, height = rectangle(s)
    bx, by, bz = shape_of(s)
    require(bz == 1 and not re.search("越界也|左上|右上|左下|倒数第|非最小|不是最小", s))
    x, y = (width - 1) % bx + 1, (height - 1) % by + 1
    valid = x * y
    bad = bool(re.search("无效|越界", q))
    require(bad != ("有效" in q))
    return result(
        "corner",
        bx * by - valid if bad else valid,
        f"右下角剩余宽 ({width}−1) mod {bx}+1={x}，高 ({height}−1) mod {by}+1={y}。"
        f"有效 {x}×{y}={valid}，无效 {bx * by - valid}。",
        "个线程",
        params=f"图像 {width}×{height}，块 {bx}×{by}，每线程一个像素。",
    )


def tile_traffic(q, s, w):
    if not re.search("矩阵乘|矩阵块|gemm|matmul", s) or not re.search("全局.{0,6}读写|全局.{0,6}流量", q):
        return
    check_dense(s)
    require(re.search("总量|总字节|合计|一共|共计", q))
    require(
        not re.search(
            "缓存命中|对齐段|向量化|精度转换|混合精度|转置|不完整|部分块|写回中间|重复加载|部分和|只统计", s
        )
    )
    m, n = map(int, extract(r"(\d+)x(\d+)个?(?:fp\d+|float|double|half)?输出", s))
    k = integer(r"k(?:维|方向)?(?:的)?(?:长度)?(?:为|是|=)(\d+)", s)
    types = set(re.findall(r"fp\d+|double|float|half", s))
    require(len(types) == 1 and min(m, n, k) > 0)
    tp = types.pop()
    size = {"fp16": 2, "half": 2, "fp32": 4, "float": 4, "fp64": 8, "double": 8}[tp]
    require(re.search(r"每(?:一)?(?:轮|阶段).{0,30}(?:各|只)(?:读|载入|加载)[一1]次", s))
    require(re.search("c初值为(?:零|0)|不读(?:取)?c|无需读(?:取)?c|c从[零0]开始", s))
    require(re.search("每个?输出.{0,8}(?:写|写回)[一1]次", s))
    stages = re.findall(r"分(?:成|为)?(\d+)个?(?:阶段|轮)", s)
    if stages:
        require(len(stages) == 1 and int(stages[0]) > 0 and k % int(stages[0]) == 0)
    reads, writes = (m + n) * k, m * n
    total = size * (reads + writes)
    proof = (
        f"按输入输出均为 {tp.upper()} 计算。K={k} 已包含全部阶段，A 和 B 读 {m}×{k}+{k}×{n}={reads} 个元素，C 只写 {writes} 个。"
        f"共 ({reads}+{writes})×{size}={total} B，即 {Fraction(total, 1024)} KiB。"
    )
    if re.search(r"(?:多少|单位|以|按|用|[（(])kib", q):
        return result("matmul", Fraction(total, 1024), proof, "kib")
    return result("matmul", total, proof, "b")


def tiled(q, s, w):
    if re.search("矩阵乘|gemm|matmul", s) and re.search(r"输出线程|复用|使用几次", q):
        check_dense(s)
        require(not re.search(r"转置|边界|跨块|多轮|不足|填充|全局复用|重复计算", s))
        require(re.search("每个?线程负责[一1]个输出|一线程一输出|每个?线程计算[一1]个输出", s))
        pair = r"(\d+)行[,、]?(\d+)列"
        dims = set(re.findall(pair + r"(?:的)?输出", s))
        dims.update(re.findall(r"输出(?:子块|小块|块|tile|矩形|区域)?(?:大小|尺寸)?(?:是|为|=|:)?" + pair, s))
        require(len(dims) == 1)
        m, n = map(int, dims.pop())
        require(0 < m * n <= 1024)
        targets = set(re.findall(r"(?:[一1]个|每个|单个|同一)([ab])(?:的)?元素", q))
        targets.update(
            re.findall(
                r"([ab])(?:的)?(?:子块|小块|块|tile|矩阵)?(?:中|里|的)(?:同一|同一个|单个|[一1]个|每个)元素",
                q,
            )
        )
        require(len(targets) == 1)
        matrix = targets.pop()
        for role, height, width in re.findall(r"([ab])(?:的)?(\d+)x(\d+)(?:的)?(?:小块|子块|tile)", s):
            require((int(height) if role == "a" else int(width)) == (m if role == "a" else n))
        count = n if matrix == "a" else m
        return result(
            "tile-load",
            count,
            f"输出块有 {m} 行、{n} 列。固定 k 时 A[i,k] 沿输出的列复用，B[k,j] 沿行复用。每个 {matrix.upper()} 元素供 {count} 个输出线程使用。",
            "个线程",
            params=f"输出块 {m} 行、{n} 列，核对 {matrix.upper()}，一线程一输出。",
        )
    if "卷积" not in s or not re.search("输入|像素|加载", q):
        return
    require(re.search(r"步长(?:为|是|=)?1(?!\d)|单位步长", s))
    require("内部" in s and not re.search("空洞|膨胀|跳过|间隔|越界|补零|跨步|多通道", s))
    if "一维卷积" in s and re.search("至少.{0,4}(?:加载|读取)|所需输入元素数", q):
        n = integer(r"(\d+)个?(?:连续)?输出", s)
        radius = integer(r"半径(?:为|是|=)?(\d+)", s)
        require(n > 0 and re.search(r"连续|相邻", s))
        return result(
            "halo-overlap",
            n + 2 * radius,
            f"步长为 1 的连续输出共用重叠输入，左右各补 {radius}，共需 {n}+2×{radius}={n + 2 * radius} 个输入。",
            "个元素",
        )
    if not re.search(r"同时|共同|重复加载|输入.{0,6}重叠", q):
        return
    require(
        re.search(r"紧挨|紧邻|相邻|相接", s)
        and not re.search(r"输出.{0,5}(?:有重叠|重叠了|存在重叠)", s.replace("没有重叠", ""))
    )
    (width, height), (kw, kh) = tile_window(s)
    require(not re.search(r"不同大小|不相等|对角|错开|空隙|有间隔|不同尺寸|第三块", s))
    horizontal = bool(re.search(r"水平|左右|横向", s))
    require(horizontal != bool(re.search(r"垂直|上下|纵向|竖直", s)))
    dx, dy = (width, 0) if horizontal else (0, height)
    x, y = width + kw - 1, height + kh - 1
    count = (x - dx) * (y - dy)
    return result(
        "halo-overlap",
        count,
        f"每块输入区域为 {x}×{y}，相邻块平移 ({dx},{dy})。两个输入矩形的交集为 ({x}−{dx})×({y}−{dy})={count} 个像素。",
        "个像素",
        params=f"输出 {width}×{height}，窗口 {kw}×{kh}（宽×高），相对位移 ({dx}, {dy})。",
    )


def lanes(s, w):
    require(
        w
        and not re.search(
            r"未对齐|向量读|条件读取|不同指令|两条指令|写入|原子|奇数|偶数|除外|不活跃|失活|禁用", s
        )
    )
    spans = set(re.findall(r"lane(?:编号|取值|取)?(?:为|从|=)?(\d+)(?:~|至|到|-)(\d+)", s))
    full = re.search("满warp|完整的?warp|整个warp|满线程束|全部lane", s)
    sizes = {int(v) for v in re.findall(r"(\d+)个?lane(?:全部|全都|均)(?:活跃|参与|执行)", s)}
    if sizes:
        require(sizes == {w})
        full = True
    if spans:
        require(len(spans) == 1)
        lo, hi = map(int, spans.pop())
        require(0 <= lo <= hi < w)
        if (lo, hi) != (0, w - 1):
            require(
                not full
                and re.search(
                    r"(?:只有|仅有?|只让|只考虑)lane\d+(?:~|至|到|-)\d+(?:为|是)?(?:活跃|参与|执行)", s
                )
            )
        return range(lo, hi + 1)
    require(full and not re.search("部分活跃|仅前|只有前|仅有|只有lane|仅lane", s))
    return range(w)


def address(raw, lane, alias="lane"):
    require(re.fullmatch(r"[a-z0-9+()*/%\-]{1,76}", raw) and not re.search(r"\+\+|--|//|/\*", raw))
    i = expr(raw, {"lane": lane, alias: lane})
    require(i >= 0)
    return i


def banks(q, s, w):
    if not ("bank" in s and re.search("冲突|conflict|不同的?字|最忙|pad|填充", q)):
        return
    threads = lanes(s, w)
    n = integer(r"(\d+)个?bank", s)
    bw = integer(r"(?:bank(?:[,、]?(?:每个?|各)|的)?(?:宽度?|大小)|每个?bank)(?:为|=|是)?(\d+)(?:字节|b)", s)
    require(
        1 <= n <= 128
        and "广播禁止" not in s
        and not re.search("不(?:可|能|允许|支持)广播|禁止广播|列主序|列优先|异或", s)
    )
    tp, name, h, stride, plus = extract(
        r"(float|int|double|half|short)([a-z_][a-z0-9_]*)\[(\d+)\](?:\[(\d+)(\+pad)?\])?", s
    )
    h = int(h)
    require(SIZES[tp] == bw and h > 0)
    sizes = re.findall(tp + r"(?:占|为|大小为)(\d+)(?:字节|b)", s)
    require(all(int(x) == bw for x in sizes))
    refs = re.findall(r"(?:读取?|访问|取自)" + re.escape(name) + r"\[([^\]]+)\](?:\[([^\]]+)\])?", s)
    if refs:
        require(len(refs) == 1)
        row, col = refs[0]
    else:
        row = extract(r"(?:读取|访问)?下标(?:为|=|是)([a-z0-9+()*/%\-]+)", s)
        col = ""
    require(bool(col) == bool(stride))
    pairs = [(address(row, i), address(col, i) if col else 0) for i in threads]
    require(all(r < h for r, c in pairs))
    pitch = int(stride or 1)
    require(pitch > 0 and all(c < pitch for r, c in pairs))
    require(not re.search("均不同|各不相同", s) or len(set(pairs)) == len(threads))

    params = f"{len(threads)} 个活跃 lane，{n} 个 bank，每个 {bw} B，声明跨度 {pitch} 个字。"

    def usage(pad):
        # Merge broadcasts before counting words per bank.
        words = {r * (pitch + pad) + c for r, c in pairs}
        return len(words), Counter(x % n for x in words)

    if plus:
        require(re.search(r"(?:最小|至少|最少)", q) and re.search(r"无冲突|避免冲突|消除冲突", q))
        for pad in range(n):
            if max(usage(pad)[1].values()) == 1:
                return result(
                    "bank-words",
                    pad,
                    f"逐个试行跨度 {pitch}+PAD，以字地址模 {n} 统计。首次每个 bank 至多一个不同字时，跨度为 {pitch + pad}，PAD={pad}。",
                    "个",
                    params=params,
                )
        return
    count, loads = usage(0)
    degree = max(loads.values())
    maximum = re.search(r"最多|最大|最忙|峰值", q)
    per_bank = re.search(r"每个?bank|(?:同|单)一?个?bank|每一?个?存储体|最忙.{0,3}bank", q)
    total = re.search(r"合计|总计|总共|一共|所有bank|全部bank", q)
    conflict = re.search(r"冲突路数|几路|冲突度|几重冲突", q)
    require(not re.search("最少|最小|减少|提升|降低|平均|多出|相比|改写|多少个?bank", q))
    if total:
        require(not per_bank and not conflict and not maximum and re.search("不同的?字", q))
        return result(
            "bank-words",
            count,
            f"广播合并相同字地址。{len(threads)} 个请求按字去重后，共需读取 {count} 个不同字。",
            "个",
        )
    require(conflict or (per_bank and maximum and re.search("不同的?字", q)))
    return result(
        "bank-words",
        degree,
        f"行跨度为 {pitch} 个字，按字地址去重后有 {count} 个不同字。模 {n} 分到 {len(loads)} 个 bank，最忙的 bank 服务 {degree} 个不同字。",
        "路" if conflict else "个",
        params=params,
    )


def segment_base(s):
    size = integer(r"(\d+)(?:字节|b)(?:对齐)?(?:段|扇区)", s)
    require(0 < size <= 4096)
    base = r"(?:首地址|首址|基址|起始地址)"
    alignment = re.findall(base + r"(?:按|为|满足)?(\d+)(?:字节|b)对齐", s)
    displacement = re.findall(
        base + r"(?:位?于|在)(?:一个?)?(\d+)(?:字节|b)(?:扇区|段)内偏移(\d+)(?:字节|b)", s
    )
    displacement += re.findall(
        base
        + r"(?:比|相对)(?:某个?|一个?)?(\d+)(?:字节|b)(?:扇区|段)的?(?:起点|起始位置|开头)(?:高出?|偏移|大)(\d+)(?:字节|b)",
        s,
    )
    if displacement:
        require(len(displacement) == 1 and not alignment)
        length, bias = map(int, displacement[0])
        require(length == size and 0 <= bias < size)
        return size, bias
    require(len(set(alignment)) == 1 and "偏移" not in s)
    aligned = int(alignment[0])
    require(aligned > 0 and aligned % size == 0)
    return size, 0


def segment_reads(s, w):
    """Return (scalar bytes, element indices). Missing lane membership is not a full-warp claim."""
    seq = re.search(r"(\d+)个?线程(?:各|每个)读取?[一1]个?连续的?(float|int|double|half|short)", s)
    if seq:
        count = int(seq[1])
        require(w and 0 < count <= w and "[" not in s and not re.search("跨束|跨warp|跳过|间隔|步长", s))
        return SIZES[seq[2]], list(range(count))
    if re.search(r"(?:一个|1个)(?:warp|线程束)的lane", s):
        require(not re.search("部分|只有|仅|失活|不活跃|前\\d+|提前|屏蔽|分支", s))
        s += "满warp"
    threads = lanes(s, w)
    widths = {int(x) for x in re.findall(r"(?:float|int|double|元素)(?:占|为|大小为)(\d+)(?:字节|b)", s)}
    widths.update(SIZES[tp] for tp in re.findall(r"(float|int|double|half|short)(?:类型的?)?数组", s))
    typed = set(
        re.findall(
            r"数组([a-z_][a-z0-9_]*)的?(?:元素)?(?:类型)?(?:为|是|=)(float|int|double|half|short)(?:类型)?", s
        )
    )
    widths.update(SIZES[tp] for _, tp in typed)
    require(len(widths) == 1)
    alias, name, idx = extract(
        r"(?:(?:lane|线程)([a-z_][a-z0-9_]{0,31})?)?(?:读取?|访问)(?:对齐的?)?(?:(?:float|int|double|half|short)数组的?)?([a-z_][a-z0-9_]*)\[([^\]]+)\]",
        s,
    )
    require(s.count("[") == 1 and all(a == name for a, _ in typed))
    bases = re.findall(r"数组([a-z_][a-z0-9_]*)的(?:首地址|首址|基址|起始地址)", s)
    require(not bases or set(bases) == {name})
    return widths.pop(), [address(idx, i, alias or "lane") for i in threads]


def segments(q, s, w):
    if not re.search(r"(?:字节|b)(?:对齐)?(?:段|扇区)", s) or not re.search("lane|线程", s):
        return
    require(not re.search(r"共享|bank|错位|缓存命中|跨指令|跨行|二维|稀疏矩阵|向量读|向量化|读写", s))
    size, bias = segment_base(s)
    word, indices = segment_reads(s, w)
    require(0 < word <= 16 and bias % word == 0)
    params = f"{len(indices)} 个线程，元素 {word} B，段长 {size} B，基址在段内偏移 {bias} B。"
    offsets = {bias + i * word for i in indices}
    parts = {p // size for off in offsets for p in range(off, off + word)}
    proof = (
        f"{len(indices)} 个线程访问 {len(offsets)} 个不同元素，元素大小为 {word} B。数组基址在段内偏移 {bias} B。"
        f"相对于基址所在段起点，请求的最低和最高字节编号为 {min(offsets)}、{max(offsets) + word - 1}。按 {size} B 分段，去重后实际触及 {len(parts)} 段。"
    )
    if re.search(r"比例|利用率|效率|百分比", q):
        require(re.search("实际需要|有效|利用率|带宽效率", q))
        if len(offsets) != len(indices):
            require(re.search("不同(?:的)?(?:有效)?字节|去重后|不重复的?字节", q))
        useful, total = len(offsets) * word, len(parts) * size
        return result(
            "segments",
            Fraction(100 * useful, total),
            proof + f"有效字节占比为 {useful}÷{total}={Fraction(useful, total)}。",
            "%",
            params=params,
        )
    if re.search(r"(?:涉及|覆盖|需要|跨越|访问|触及).{0,14}(?:段|扇区)|段数|扇区数", q):
        require(not re.search("总字节数|额外|多出|多几个|比原|少几个|节省", q))
        return result("segments", len(parts), proof, "段", params=params)


def static_storage(q, s, w):
    if "__shared__" not in s or "字节" not in q or not re.search(r"总共|共需|总量|总计|合计", q):
        return
    require("每个线程块" in q or re.search("每块|单块|一个块", q))
    require(
        not re.search(r"extern|动态分配|另加|指针|额外申请|sizeof|结构体|寄存器|全网格|硬件分配|填充后", s)
    )
    require(not re.search("对齐", s) or re.search("忽略.{0,8}对齐|不计.{0,8}对齐", s))
    decls = re.findall(
        r"__shared__(float|int|short|double|half|char)([a-z_]\w*)((?:\[\d+\]){1,4});", s, flags=re.ASCII
    )
    require(len(decls) == s.count("__shared__") and len({name for tp, name, shape in decls}) == len(decls))
    detail = []
    total = 0
    for tp, name, shape in decls:
        size = integer(tp + r"(?:占|大小为|为)(\d+)(?:字节|b)", s)
        dims = list(map(int, re.findall(r"\d+", shape)))
        require(size == SIZES[tp] and min(dims) > 0)
        part = size
        for d in dims:
            part *= d
        require(part <= 2**31)
        detail.append(f"{name}{shape} 占 {part} B")
        total += part
    return result("allocation", total, "。".join(detail) + f"。每块合计 {total} B，各维长度均已计入。", "b")


def image_divergence(q, s, w):
    """Use the same boundary counter for a whole grid and an isolated clipped tile."""
    if not w or "warp" not in q or not re.search("图像|像素|界内|越界", s):
        return
    if not re.search(r"分歧|发散|同时.{0,6}(?:真.{0,3}假|越界.{0,3}未越界)", q):
        return
    require(
        not re.search(
            r"不分歧|不发散|无分歧|不发生|不出现|y最快|逐列|分开判断|只看x|只看y|提前退出|重排|比例|百分|或条件|条件或",
            s,
        )
    )
    check_grid(s)
    check_polarity(q)
    from course_checks import warp_stats

    bx, by, bz = shape_of(s)
    require(bz == 1)
    if re.search("整个网格|全网格|全图", q):
        require(re.search(r"向上取整|最小覆盖", s))
        require(re.search("每个?线程(?:对应|处理|负责)[一1]个像素|一线程一像素", s))
        width, height = rectangle(s)
    else:
        require(re.search("右下角|角块|单块|一个块", s))
        width, height = map(int, extract(r"局部x(?:小于|<)(\d+)(?:且|&&)y(?:小于|<)(\d+)", s))
        require(0 < width <= bx and 0 < height <= by)
    total, mixed, _ = warp_stats(width, height, bx, by, w)
    return result(
        "divergence",
        mixed,
        f"块内按 x 最快线性化，逐束检查 x<{width} 且 y<{height}。{total} 束中，只有 {mixed} 束同时有有效、无效线程。",
        "个warp",
    )
