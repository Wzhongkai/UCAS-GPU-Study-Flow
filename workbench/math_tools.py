"""Deterministic formula adapters for numeric GPU questions."""

import re
import unicodedata
from collections import Counter
from fractions import Fraction


def result(method, value, proof, unit="", *, params=""):
    evidence = dict(method="calc-" + method, value=value, unit=unit, proof=proof)
    if params:
        evidence["params"] = params
    return evidence


def ceil(n, d):
    return -(-n // d)


def simd(groups, first, remaining, second, repack, width=32):
    if (
        any(type(v) is not int for v in (groups, first, remaining, second, width))
        or type(repack) is not bool
        or min(groups, first, remaining, second, width) <= 0
        or not remaining <= width <= 128
    ):
        return None
    lanes = groups * remaining
    later = ceil(lanes, width) if repack else groups
    useful = groups * width * first + lanes * second
    slots = width * (groups * first + later * second)
    return result(
        "simd",
        Fraction(100 * useful, slots),
        f"前后段分别发射 {groups} 和 {later} 束。有效线程指令 {useful} 条，"
        f"发射槽位 {slots} 个。利用率为 {useful}÷{slots}×100%。",
        "%",
        params=f"初始 {groups} 束，每束 {width} 线程，公共段 {first} 条，每束继续 {remaining} 线程，后段 {second} 条。"
        + ("跨束打包。" if repack else "保留原束。"),
    )


def _numbers(text, pattern):
    matches = {tuple(map(int, m.groups())) for m in re.finditer(pattern, text)}
    return matches.pop() if len(matches) == 1 else None


def warp_width(text):
    """Read only width declarations. Survivors per original warp are not its width."""
    if re.search(
        r"(?:warp|线程束|束)(?:的)?(?:宽度?|大小|size)(?:为|是|=)?(?:未知|不确定|不详|可变|未给|未指定|不固定)|wavefront|amd",
        text,
    ):
        return None
    widths = {
        int(m[1])
        for pat in (
            r"(?:warp|线程束|束)(?:的)?(?:宽度?|大小|size|width|线程数)(?:为|是|=|:)?(\d+)",
            r"(?:warp|线程束)(?:由|最多容纳)(\d+)个?(?:线程|lane)",
            r"(?<![a-z])(?:warpsize|束宽)(?:为|是|=|:)?(\d+)",
            r"(?:完整的?|满)(\d+)个?线程(?:warp|线程束)",
            r"(?:完整的?|满|新)(?:warp|线程束)(?:的|有|含有?|包含|由|最多容纳|为|=)(\d+)个?(?:线程|lane)",
            r"(?<!原)(?<!每)(?<!每个)(?:warp|线程束)(?:含有?|包含|有|为|=)(\d+)个?(?:线程|lane)(?!继续|活跃|参与|执行|走|进入|保留|需要)",
            r"(\d+)个?线程(?:组成|构成)一个(?:warp|线程束)",
        )
        for m in re.finditer(pat, text)
    }
    if not widths:
        # "per warp K threads" alone may also describe survivors, so require
        # an explicit declaration of the packet's full size.
        by_count = re.findall(r"每个?(?:warp|线程束)(?:包含|含|有)(\d+)个?线程(?:组成|构成|[,。;]|$)", text)
        widths.update(map(int, by_count))
    if len(widths) > 1:
        return None
    w = widths.pop() if widths else 32
    return w if 1 <= w <= 128 else None


FULL = r"个?(?:满|完整的?)(?:\d+个?线程)?(?:warp|线程束)"
SURVIVORS = r"(?:每个?原?(?:warp|线程束|束)|各束)(?:恰有|仅有|只有|剩下?|留下|保留|有|仍有|还剩|仅剩)(\d+)个?(?:线程|lane)"


def pack_policy(q):
    """Use the same scope check for model fields and raw-text verification."""
    if re.search(
        r"是否|未知|不确定|无法确定|未说明|部分束|有些束|其余束|有的束|各不相同|有些warp|不一定|仅在块内|各自块内|块内重组|改为",
        q,
    ):
        return None
    scope = r"(?:跨(?:所有|全部)?原?(?:线程束|束|warp)|(?:在)?(?:全部|所有)原?(?:warp|线程束)之间|全局)"
    action = r"[,、]?(?:重新|紧密|紧凑|再次|统一|进行)*(?:打包|重组|编组|重排|压紧|分组)"
    no = r"(?:禁止|不允许|不进行|不做|没有|无需|不能|不)(?:" + scope + r"|重组|重排|重新打包)|保留原束|按原束"
    keep = bool(re.search(no, q))
    packed = bool(re.search(scope + action, re.sub(no, "", q)))
    return packed if packed != keep else None


def _simd(q, w):
    if not (
        w and re.search(r"(?:simd)?(?:利用率|效率)", q) and re.search(r"两阶段|两段|合计|整体|总利用率", q)
    ):
        return
    initial = _numbers(q, r"(\d+)" + FULL)
    common = _numbers(
        q,
        r"(?:全体|全员|所有线程)?(?:先|首先|起初|开始|第一阶段|公共段)(?:大家|全员|都|共同)?(?:执行|发射)(\d+)条",
    )
    left = _numbers(q, SURVIVORS)
    later = _numbers(
        q,
        r"(?:后再?|随后再?|再|继续|第二阶段|按原束(?:再)?|保留原束(?:再)?|后段)(?:执行|发射|做)(\d+)条",
    )
    if not (initial and common and left and later):
        return
    pack = pack_policy(q)
    if pack is None:
        return
    return simd(initial[0], common[0], left[0], later[0], pack, w)


def _budget(q):
    total = _numbers(q, r"共享(?:存储|内存)(?:总量|总容量|容量)(?:为|=)?(\d+)kib")
    blocks = _numbers(q, r"同时(?:容纳|放置|放下|驻留)(\d+)块")
    reserved = _numbers(q, r"每块(?:预留|保留|固定占用)(\d+)个?float")
    threads = _numbers(q, r"块内(?:有)?(\d+)个?线程")
    if (
        total
        and blocks
        and reserved
        and threads
        and all((total[0], blocks[0], threads[0]))
        and re.search(r"每个?线程最多.*(?:float|浮点数)", q)
        and re.search(r"仅考虑|只考虑", q)
    ):
        cap = (total[0] * 1024) // blocks[0] // 4
        val = (cap - reserved[0]) // threads[0]
        if val >= 0:
            return result(
                "budget",
                val,
                f"每块至多容纳 {cap} 个 float。扣除固定 {reserved[0]} 个后，"
                f"给 {threads[0]} 个线程均分并向下取整，得到 {val}。",
            )


def _halo(q):
    shape = _numbers(q, r"宽(?:为|=)?(\d+)[,、]高(?:为|=)?(\d+)")
    kernel = _numbers(q, r"(\d+)x(\d+)(?:的)?(?:卷积)?核")
    if not (
        shape
        and kernel
        and min(shape + kernel) > 0
        and all(n % 2 for n in kernel)
        and re.search(r"居中", q)
        and re.search(r"输出大小不变|同尺寸输出|same", q)
        and re.search(r"越界.*零|补零", q)
    ):
        return
    # Tensor convention follows the order stated for the image and filter.
    if kernel[0] != kernel[1] and not re.search(r"(?:宽x高|按宽高|核按宽、高)", q):
        return
    width, height = shape
    kw, kh = kernel
    padded = (width + kw - 1) * (height + kh - 1)
    if re.search(r"补零(?:格|单元).*(?:总数|多少|几个)|(?:总数|多少).*补零(?:格|单元)", q):
        if not re.search(r"含四角|包含四角|计入四角", q):
            return
        return result(
            "halo",
            padded - width * height,
            f"计入四角时，扩展区域面积为 {padded}，原图面积为 {width * height}，两者作差。",
        )
    if "跳过越界" in q and re.search(r"乘法(?:总数|次数)|多少次乘法", q):

        def pairs(n, k):
            d = min(k // 2, n - 1)
            return n * (1 + 2 * d) - d * (d + 1)

        x, y = pairs(width, kw), pairs(height, kh)
        return result(
            "halo",
            x * y,
            f"横纵两轴合法的输出与核坐标对分别有 {x} 和 {y} 个，相乘得到乘法总数。",
        )


def _bank(q, w):
    decl = re.search(r"float([a-z]\w*)\[(\d+)\]\[(\d+)\]", q)
    lane = re.search(r"lane([a-z]\w*)读", q)
    caps = _numbers(q, r"(\d+)个bank[,、](\d+)b(?:一字|一个字|每字)")
    if not (
        decl
        and lane
        and caps
        and w
        and "行主序" in q
        and re.search(r"整个warp|完整warp", q)
        and re.search(r"冲突(?:路数|度)|几路冲突", q)
    ):
        return
    name, h, stride = decl.groups()
    h, stride = int(h), int(stride)
    nbank, word = caps
    if nbank <= 0 or not 1 <= w <= 128 or word != 4:
        return
    t = re.escape(lane[1])
    expr = re.search("读" + re.escape(name) + r"\[([^\]]+)\]\[([^\]]+)\]", q)
    if not expr:
        return

    def affine(s):
        if s.isdigit():
            return 0, int(s)
        a = re.fullmatch(r"(?:(\d+)\*)?" + t + r"(?:\*(\d+))?(?:\+(\d+))?", s)
        if a and not (a[1] and a[2]):
            return int(a[1] or a[2] or 1), int(a[3] or 0)

    row, col = map(affine, expr.groups())
    if row is None or col is None:
        return
    coords = [(row[0] * i + row[1], col[0] * i + col[1]) for i in range(w)]
    if any(not (0 <= a < h and 0 <= b < stride) for a, b in coords):
        return
    addresses = {a * stride + b for a, b in coords}
    if len(addresses) != w and ("各不相同" in q or "均不同" in q):
        return
    usage = Counter(addr % nbank for addr in addresses)
    return result(
        "bank",
        max(usage.values()),
        f"每个 lane 的字地址为行号×{stride}+列号。按地址去重后模 {nbank}，"
        f"共访问 {len(usage)} 个 bank，单个 bank 最多收到 {max(usage.values())} 个不同字。",
    )


def _bandwidth(q):
    matrix = re.search(r"(?:三个|3个)(\d+)阶(?:的)?(double|float|fp32|fp64|fp16|half)方阵", q)
    elapsed = re.search(r"(?:计时|耗时|用时)(\d+(?:\.\d+)?)(ns|us|μs|ms|s)", q)
    op = re.search(r"(?<![a-z0-9])c(\+?=)ab", q)
    # Text has no spaces after normalization, so allow an operation after Chinese.
    if not (
        matrix
        and elapsed
        and op
        and re.search(r"(?:仅|只)统计|(?:仅|只)计", q)
        and re.search(r"必需的?整阵读写|整阵必需读写", q)
        and re.search(r"有效带宽.*gb/s", q)
    ):
        return
    n = int(matrix[1])
    size = {"double": 8, "fp64": 8, "float": 4, "fp32": 4, "half": 2, "fp16": 2}[matrix[2]]
    count = 4 if op[1] == "+=" else 3
    scale = {"ns": 1, "us": 1000, "μs": 1000, "ms": 1000000, "s": 1000000000}[elapsed[2]]
    time = Fraction(elapsed[1]) * scale
    if not n or not time:
        return
    bytes_ = count * n * n * size
    return result(
        "bandwidth",
        bytes_ / time,
        f"必需整阵读写共 {count} 次，每次 {n}²×{size} 字节。{bytes_} 字节÷{time} 纳秒，换算为 GB/s。",
        "gb/s",
    )


def _triton(q):
    n = _numbers(q, r"(?:网格处理|元素总数为?|总共(?:有|处理))(\d+)个?元素")
    b = _numbers(q, r"(?:一个|每个)程序(?:负责|处理)(\d+)个?(?:连续)?(?:位置|元素)")
    if (
        n
        and b
        and min(n + b) > 0
        and "triton" in q
        and "一维" in q
        and re.search(r"向上取整|最小覆盖", q)
        and re.search(r"屏蔽|掩码", q)
        and re.search(r"(?:最后(?:一个)?|末)程序.*(?:写入|写出|有效)", q)
    ):
        prior = (ceil(n[0], b[0]) - 1) * b[0]
        return result(
            "triton",
            n[0] - prior,
            f"先前的完整程序写入 {prior} 个元素，最后一个程序写入 {n[0]}−{prior} 个元素。",
        )


def _programs(q, w):
    sm = _numbers(q, r"(\d+)个sm")
    limits = _numbers(q, r"(\d+)个寄存器[,、](\d+)(?:个)?warp[,、](?:最多|至多)(\d+)块")
    program = _numbers(q, r"每个?程序(?:占|使用)(?:一|1)块[,、](?:用|使用)(\d+)个?warp")
    regs = _numbers(q, r"每线程(?:实际)?(?:用|使用|占用)(\d+)个?寄存器")
    rows = _numbers(q, r"处理(\d+)行")
    if (
        sm
        and limits
        and program
        and regs
        and rows
        and w
        and min(sm + limits + program + regs + rows) > 0
        and re.search(r"每行(?:只|仅)?(?:用|使用)(?:1|一)个程序", q)
        and re.search(r"(?:多少|几)批", q)
        and "全卡" in q
    ):
        caps = [
            limits[0] // (program[0] * w * regs[0]),
            limits[1] // program[0],
            limits[2],
        ]
        capacity = sm[0] * min(caps)
        if capacity:
            return result(
                "programs",
                ceil(rows[0], capacity),
                f"寄存器、warp 和块数限制每 SM 分别驻留 {caps[0]}、{caps[1]}、{caps[2]} 个程序。"
                f"整卡驻留 {capacity} 个程序，{rows[0]} 行除以该容量后向上取整。",
            )


def _fft(q):
    n = _numbers(q, r"(?:长度|点数)(?:为|=)?(\d+)")
    groups = _numbers(q, r"(\d+)组(?:实数)?信号")
    size = _numbers(q, r"每个复数(?:用|占用|占|为)(\d+)(?:b|字节)")
    if (
        n
        and groups
        and size
        and min(n + groups + size) > 0
        and "一维" in q
        and "实数fft" in q
        and "半谱" in q
        and re.search(r"非负频率|非冗余", q)
        and re.search(r"多少字节|字节数", q)
        and re.search(r"无对齐填充|不考虑对齐|无填充", q)
    ):
        half = n[0] // 2 + 1
        return result(
            "fft",
            half * groups[0] * size[0],
            f"每组保留 ⌊{n[0]}÷2⌋+1={half} 项，包括直流分量。乘以 {groups[0]} 组和 {size[0]} 字节。",
            "b",
        )


def warp_coordinates(shape, index, width=32):
    """Enumerate active local coordinates of one hardware warp, x fastest."""
    if (
        len(shape) != 3
        or any(type(n) is not int or n < 1 for n in (*shape, width))
        or type(index) is not int
    ):
        return []
    x, y, z = shape
    size = x * y * z
    if width > 128 or size > 1024 or z > 64 or index < 0 or index * width >= size:
        return []
    return [(i % x, i // x % y, i // (x * y)) for i in range(index * width, min(size, (index + 1) * width))]


def _warp_span(q, w):
    if not w or not re.search(r"x(?:维|方向)?最快|x优先", q):
        return
    if re.search(
        r"起始|从[1一]开始|从[1一]计|从[1一]编号|从[1一]算|从[1一]起|从[1一]数|全局|全块|屏蔽|失活|分支|条件|边界|剔除|活跃|掩码|仅有|不满|越界|矩阵|数组|重排|不含|反向|y最快",
        q,
    ):
        return
    shapes = re.findall(
        r"(?:线程块|block(?:dim)?)(?:形状|大小|尺寸|维度)?(?:为|是|=|:)?\(?(\d+)[x,](\d+)(?:[x,](\d+))?(?![\dx])",
        q,
    )
    ids = re.findall(
        r"(?:编号(?:为|是|=)?(\d+)的(?:warp|线程束)|(?:warp|线程束)(?:编号|id|#)(?:为|是|=)?(\d+))", q
    )
    if len(ids) != 1 or len(shapes) != 1:
        return
    shape = tuple(int(v or 1) for v in shapes[0])
    index = int("".join(ids[0]))
    coords = warp_coordinates(shape, index, w)
    if not coords:
        return
    axes = [
        i
        for i, pat in enumerate(
            [r"列号|threadidx\.x|x坐标", r"行号|threadidx\.y|y坐标", r"层号|threadidx\.z|z坐标"]
        )
        if re.search(pat, q)
    ]
    if len(axes) != 1 or not re.search(
        r"(?:覆盖|含|涉及)(?:了|有)?(?:几|多少)(?:个|种)?(?:不同|相异)(?:的)?(?:局部|块内)?(?:行号|列号|层号|threadidx\.[xyz]|[xyz]坐标)",
        q,
    ):
        return
    axis = axes[0]
    values = sorted({c[axis] for c in coords})
    start = index * w
    return result(
        "warp-span",
        len(values),
        f"按 x 优先、编号从 0 开始，块尺寸 {shape}。线性编号为 {start} 到 {start + len(coords) - 1}，对应 threadIdx.{'xyz'[axis]} 取值 {values}，共 {len(values)} 种。",
    )


def solve(stem, shared=""):
    """Calculate a uniquely identified target without consuming options or answers."""
    if not stem or len(stem) + len(shared) > 16000 or "<<<" in stem or "__global__" in shared:
        return

    def normalize(s):
        return (
            re.sub(r"\s+", "", unicodedata.normalize("NFKC", s).lower()).replace("×", "x").replace("−", "-")
        )

    q = normalize(stem)
    if re.search(
        r"(?<!\d)-\d|(?<!\d)\d{10,}|改为|改成|改用|替换|步长(?:为|=)[2-9]|不一定|动态调整|选择错误|反例",
        q,
    ):
        return
    width = warp_width(q + "。" + normalize(shared))
    results = [
        v
        for v in (
            _simd(q, width),
            _budget(q),
            _halo(q),
            _bank(q, width),
            _bandwidth(q),
            _triton(q),
            _programs(q, width),
            _fft(q),
            _warp_span(q, width) if not shared.strip() else None,
        )
        if v is not None
    ]
    if len(results) == 1:
        return results[0]
