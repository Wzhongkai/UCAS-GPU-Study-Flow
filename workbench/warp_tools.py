"""Finite lane enumeration for teaching examples, without executing user code."""

import operator
import re
from fractions import Fraction
from math import prod

from kernel_tools import expr, extract, integer, require
from math_tools import FULL, SURVIVORS, ceil, pack_policy, result, warp_coordinates

OPS = {
    "<": operator.lt,
    ">": operator.gt,
    "<=": operator.le,
    ">=": operator.ge,
    "==": operator.eq,
    "!=": operator.ne,
}
ATOM = r"(?:[\da-z_().%*/+\-]|&(?!&))+"
COND = rf"{ATOM}(?:==|!=|<=|>=|<|>){ATOM}"
PRED = rf"{COND}(?:(?:\|\||&&){COND})*"


def composite(method, kind, value, proof, *, params=""):
    return dict(result(method, value, proof, params=params), kind=kind)


def predicate(test, env):
    """A disjunction of conjunctions of simple C integer comparisons."""
    require(len(test) <= 120 and not re.search(r"\+\+|--|//|/\*", test))

    def compare(part):
        left, op, right = re.split(r"(<=|>=|==|!=|<|>)", part)
        # C's bitwise & binds more weakly than equality. Require explicit grouping.
        for side in [left, right]:
            require("&" not in side or re.fullmatch(r"\([a-z0-9_]+&\d+\)", side))
        return OPS[op](expr(left, env), expr(right, env))

    return any(
        all(parts) for parts in [[compare(c) for c in group.split("&&")] for group in test.split("||")]
    )


def shape_of(s):
    sizes = set()
    for x, y, z in re.findall(
        r"(?:线程块|每块|block(?:dim)?)(?:的)?(?:形状|大小|尺寸|维度)?(?:为|是|=|:)?(?:dim3)?\(?(\d+)[x,](\d+)(?:[x,](\d+))?(?![\dx])",
        s,
    ):
        sizes.add((int(x), int(y), int(z or 1)))
    for x, y, z in re.findall(r"(\d+)x(\d+)(?:x(\d+))?(?:的)?(?:二维|三维)?(?:线程块|块|block)", s):
        sizes.add((int(x), int(y), int(z or 1)))
    for n in re.findall(r"(?:一维线程块|一维block|块内)(?:中|含有?|有|共|共有|包含|:|=)*(\d+)个?线程", s):
        sizes.add((int(n), 1, 1))
    for n in re.findall(r"(?:每个?(?:线程)?块|一维块)(?:有|启动|包含|含|=)?(\d+)个?线程", s):
        if not sizes:
            sizes.add((int(n), 1, 1))
        else:
            require(all(prod(v) == int(n) for v in sizes))
    require(len(sizes) == 1)
    shape = sizes.pop()
    require(warp_coordinates(shape, 0))
    return shape


def check_layout(s):
    """Enumeration assumes zero-based, x-fastest indexing and no prior filtering."""
    require(
        not re.search(
            r"(?:[yz](?:方向|维)?|列)(?:优先|最快|先变化)|x(?:方向|维)?(?:最慢|最后变化)|"
            r"(?:非|不按|不是)x(?:方向|维)?(?:优先|最快)|从[一1](?:开始|起|编号|计数)|"
            r"(?:仅|只|部分|少数|剩余|一半)[^。;]{0,14}(?:线程|lane)[^。;]{0,5}(?:参与|活跃|执行|判断)|"
            r"提前退出|初始掩码|过滤掉|已屏蔽|有线程退出|失活|部分活跃",
            s,
        )
    )


def check_polarity(q):
    """Do not assign an affirmative count to a negated or complementary set."""
    require(
        not re.search(
            r"(?:没|不|未|无|非|零)[^,。;:?!]{0,7}(?:分歧|发散|越界|有效|无效|满足条件|走真|走假)|"
            r"(?:分歧|发散|越界|有效|无效)(?:次数|数量|数目|数)?(?:为|是|=)(?:零|0)|"
            r"不执行|不走|不满足|取反|反向判断|相反条件|排除|除去",
            q,
        )
    )


def mapping(q, s, w):
    if not w or not re.search(r"warp|线程束", q) or not re.search(r"threadidx|块内线程号", s):
        return
    require(
        not re.search(
            r"全局|屏蔽|非活跃|失活|从[一1](?:开始|起|编号)|[yz](?:方向)?最快|重排|重组|越界|退出|return|else|部分线程",
            s,
        )
    )
    check_layout(s)
    check_polarity(q)
    shape = shape_of(s)
    if "lane" in q and re.search(r"哪|几号|多少|编号|分别|求|位于|对应|是多少", q) and "threadidx." not in s:
        x, y, z = extract(r"threadidx(?:为|是|=|:)?(?:dim3)?\((\d+),(\d+)(?:,(\d+))?\)", s)
        x, y, z = int(x), int(y), int(z or 0)
        require(all(t < n for t, n in zip((x, y, z), shape, strict=True)))
        tid = x + shape[0] * (y + shape[1] * z)
        wid, lane = divmod(tid, w)
        require(not re.search(r"lane.{0,10}(?:warp|线程束).{0,4}(?:分别|依次|号)", q))
        require(not re.search(r"相邻|偏移|下一|前一|换算后|移动|同一束", q))
        return composite(
            "warp-lane",
            "warp_lane",
            (wid, lane),
            f"块内 x 最快。线性编号 {x}+{shape[0]}×({y}+{shape[1]}×{z})={tid}，除以 {w} 得 warp {wid}，余数为 lane {lane}。",
            params=f"块形状 {shape}，局部坐标 {(x, y, z)}，束宽 {w}。",
        )
    question = re.search(r"真分支|假分支|条件为[真假]|满足条件|发散|分歧|同时出现真|发射", q)
    if not question:
        return
    aliases = dict(
        re.findall(
            r"(?:int)?([a-z][a-z0-9_]*?)(?:=|表示|为|是)(threadidx\.[xyz]|块内线程号|lane号?)(?![+%*\-])", s
        )
    )
    raw = re.findall(
        rf"if\(({PRED})\)|(?:判断|条件为|随后|若|当|条件是|条件:)(?!if\()({PRED})(?![&|+*/%<>=\-])", s
    )
    require(len(raw) == 1 and s.count("if(") <= 1)
    test = "".join(raw[0])
    names = {
        "threadidx.x": "x",
        "threadidx.y": "y",
        "threadidx.z": "z",
        "块内线程号": "tid",
        "lane": "lane",
        "lane号": "lane",
    }
    for key in ("threadidx.x", "threadidx.y", "threadidx.z"):
        test = test.replace(key, names[key])
    ids = re.findall(
        r"(?:第(\d+)号(?:warp|线程束)|(?:warp|线程束)(?:编号|号|id|#)?(?:为|是|=)?(\d+)(?!\d|个|线程)|编号为?(\d+)的(?:warp|线程束))",
        s,
    )
    require(len(ids) <= 1 and not re.search("第[一二三四五六七八九十0-9]+个(?:warp|线程束)", s))
    indices = [int("".join(ids[0]))] if ids else range(ceil(prod(shape), w))
    counts = []
    for i in indices:
        coords = warp_coordinates(shape, i, w)
        require(coords)
        hits = 0
        for lane, (x, y, z) in enumerate(coords):
            env = dict(x=x, y=y, z=z, lane=lane, tid=i * w + lane)
            env.update({a: env[names[b]] for a, b in aliases.items()})
            hits += predicate(test, env)
        counts.append((hits, len(coords) - hits))
    params = f"块形状 {shape}，束宽 {w}，条件 {test}。" + (
        f"只查第 {indices[0]} 号束。" if ids else "统计整块。"
    )
    desc = f"块尺寸 {shape}，按 x 优先，每 {w} 个线程一束。"
    if len(counts) <= 16:
        desc += f"各待查束的（真，假）线程数为 {counts}。"
    if re.search(r"发射.{0,8}(?:warp|线程束)指令|(?:warp|线程束)指令.{0,6}发射", q):
        common = integer(r"(?:先|共同)执行(\d+)条(?:公共|共同)?指令", s)
        yes = integer(r"(?:的路径|真分支|真路径)(?:有|执行)(\d+)条", s)
        no = integer(r"(?:其余|假|否则|其他)(?:路径|分支)?(?:有|执行)(\d+)条", s)
        ny, nf = sum(a > 0 for a, b in counts), sum(b > 0 for a, b in counts)
        issued = common * len(counts) + ny * yes + nf * no
        return result(
            "warp-issue",
            issued,
            desc + f"非空路径才发射。共 {len(counts)}×{common}+{ny}×{yes}+{nf}×{no}={issued} 条 warp 指令。",
            "条指令",
            params=params + f"公共 / 真 / 假路径分别为 {common}、{yes}、{no} 条。",
        )
    if re.search(r"(?:多少|几个?).{0,7}(?:warp|线程束)|(?:warp|线程束)(?:的)?数", q) and re.search(
        r"分歧|发散|同时出现真", q
    ):
        require(not ids and not re.search("不发散|不分歧|没有发散|无分歧", q))
        total = sum(a > 0 and b > 0 for a, b in counts)
        return result(
            "warp-issue", total, desc + f"真、假两组均非空的束共 {total} 个。", "个warp", params=params
        )
    if re.search(r"多少个?线程|几个线程|线程数", q) and re.search(
        "真分支|条件为真|满足条件|假分支|条件为假", q
    ):
        require(ids or re.search(r"全块|整个块|块内共|整个线程块", q))
        false_path = bool(re.search(r"假分支|条件为假", q))
        total = sum(pair[int(false_path)] for pair in counts)
        return result(
            "warp-issue", total, desc + f"符合所问分支的线程共 {total} 个。", "个线程", params=params
        )


def packed(q, s, w):
    if (
        not w
        or not re.search("最少|至少|空位|空闲|空槽|最小", q)
        or not re.search(r"重组|打包|编组|重排|压紧", s)
    ):
        return
    require(
        not re.search("效率|利用率|不允许|禁止|块间不能|不跨|不能跨|部分束|其余束|未知|各不相同|未说明", s)
    )
    n = integer(r"(\d+)" + FULL, s)
    live = (
        integer(SURVIVORS, s)
        if re.search(SURVIVORS, s)
        else integer(FULL + r"(?:各有|各留|各剩)(\d+)个?线程", s)
    )
    require(n > 0 and 0 < live <= w)
    blocks = re.findall(r"(\d+|[两二三四五六七八九十])个(?:线程)?块[,、]?(?:各有|各含|每块有|每块含|每块)", s)
    if blocks:
        require(len(blocks) == 1 and re.search("依次|分别", q))
        b = blocks[0]
        b = int(b) if b.isdecimal() else "零一二三四五六七八九十".index(b.replace("两", "二"))
        local = re.search(r"块内(?:紧密|独立|重新)?(?:重组|编组|打包|重排)", q)
        global_ = re.search(r"(?:块之间|跨块|跨线程块|全局)(?:统一|重新|紧密)?(?:重组|打包|编组|重排)", q)
        require(b > 0 and local and global_ and not re.search("最多|容量限制", q))
        a, c = b * ceil(n * live, w), ceil(b * n * live, w)
        pair = (a, c) if local.start() < global_.start() else (c, a)
        return composite(
            "warp-pack",
            "counts",
            pair,
            f"每块有 {n}×{live}={n * live} 个活跃线程。块内分别向上取整得到 {b}×⌈{n * live}/{w}⌉={a} 束，跨块统一取整得到 ⌈{b * n * live}/{w}⌉={c} 束。",
            params=f"{b} 个块，每块 {n} 束，束宽 {w}，每束继续 {live} 线程。分别核对块内和跨块。",
        )
    require(pack_policy(s) is True and "个块" not in s and "线程块" not in s)
    groups = ceil(n * live, w)
    slack = groups * w - n * live
    proof = f"共 {n}×{live}={n * live} 个线程，按每束 {w} 个紧密重组得 {groups} 束，末束空位 {groups}×{w}−{n * live}={slack}。"
    need = re.search(r"(?:几个|多少个?|所需|最少需要).{0,4}(?:warp|线程束|束)", q)
    empty = re.search(r"空位|空闲|空槽", q)
    if need and empty and need.start() < empty.start():
        return composite(
            "warp-pack",
            "tail",
            (groups, slack),
            proof,
            params=f"原有 {n} 束，每束继续 {live} 线程，新束宽 {w}。",
        )
    if need and not empty:
        return result("warp-pack", groups, proof, "个warp")
    if empty and not need:
        return result("warp-pack", slack, proof, "个")


def lane_names(text, width):
    """Keep the source variable name, even if it is a multi-letter C identifier."""
    names = {"lane"}
    ident = r"(?<![a-zA-Z_0-9])(?:int)?([a-zA-Z_][a-zA-Z0-9_]{0,31})"
    interval = r"0(?:到|~|至|-)(\d+)"
    patterns = [
        ident
        + r"(?:为|是|记为|表示|=)(?:该线程的)?(?:"
        + interval
        + r"的?)?lane(?:号|编号|id)?(?!号|编号|[a-z0-9/+\-*&%])",
        ident + r"从" + interval,
        r"lane(?:号|编号)(?:为|记为|是|用)([a-zA-Z_][a-zA-Z0-9_]{0,31})",
    ]
    for pat in patterns:
        for match in re.finditer(pat, text):
            if match.lastindex == 2:
                require(int(match[2]) == width - 1)
            names.add(match[1])
    return names


def simple_loop(q, s, w):
    if not w or "for(" not in s or not re.search("发射|轮次|线程次数", q):
        return
    require(re.search(r"满warp|完整(?:的)?warp|满线程束|所有lane", s) and s.count("for(") == 1)
    require(not re.search(r"break|continue|return|while\(|if\(|提前退出|部分活跃|ifelse|展开因子", s))
    counter, start, op, bound, step, _mark = extract(
        r"for\((?:(?:unsigned)?int)?([a-z_][a-z0-9_]{0,31})=(\d+);\1(<|<=)([a-z_0-9%*/+()\-]{1,120});(?:\+\+\1|\1\+\+|\1\+=(\d+))\)\{?([a-z_]\w*)\(\);\}?",
        s,
    )
    require(not re.search(rf"(?<![a-z_]){counter}(?![a-z_])", bound) and not re.search(r"\+\+|--|//", bound))
    require(len(re.findall(r"[a-z_]\w*\(\);", s)) == 1)
    names = lane_names(s, w)
    require(counter not in names)
    trips = []
    for lane in range(w):
        env = dict.fromkeys(names, lane)
        limit = expr(bound, env) + int(op == "<=")
        trips.append(max(0, ceil(limit - int(start), int(step or 1))))
    rounds, count = max(trips), sum(trips)
    params = f"束宽 {w}，初值 {start}，条件 {counter} {op} {bound}，增量 {step or 1}。"
    proof = f"按 lane 枚举循环次数，前 {min(len(trips), 10)} 项为 {trips[:10]}。发射轮数取最大值 {rounds}，有效线程次数求和为 {count}。"
    issue = re.search(r"发射.{0,4}(?:轮|次)|发射轮数", q)
    active = re.search(r"线程次数|线程次|实际执行.{0,8}总(?:和|次数)|所有线程.{0,6}(?:共|总)", q)
    if issue and active and issue.start() < active.start():
        return composite("warp-loop", "loop", (rounds, count), proof, params=params)
    if issue and not active:
        return result("warp-loop", rounds, proof, "轮", params=params)
    if active and not issue:
        return result("warp-loop", count, proof, "次", params=params)


def branch_tree(code):
    """Grammar: a sequence of marker(); and braced if/else. Reject any other statement."""
    require(len(code) <= 1800)
    pos = 0
    labels = set()

    def block(depth):
        nonlocal pos
        require(depth <= 10)
        body = []
        while pos < len(code) and code[pos] != "}":
            match = re.match(r"([a-zA-Z_][a-zA-Z0-9_]*)\(\);", code[pos:])
            if match:
                label = match[1]
                require(label not in labels and label not in {"if", "return", "for", "while"})
                labels.add(label)
                body.append(label)
                pos += match.end()
                continue
            m = re.match(r"if\(([^{};]{1,120})\)\{", code[pos:])
            require(m and re.fullmatch(PRED, m[1]))
            pos += m.end()
            yes = block(depth + 1)
            no = []
            if code.startswith("else{", pos):
                pos += 5
                no = block(depth + 1)
            body.append((m[1], yes, no))
        if depth > 0:
            require(code[pos : pos + 1] == "}")
            pos += 1
        require(body)
        return body

    tree = block(0)
    require(pos == len(code))
    return tree


def trace_masks(tree, envs):
    """Record current masks and pending false paths for a true-first, out-of-stack PC."""
    events = {}

    def walk(body, active, pending):
        if not active:
            return
        for stmt in body:
            if isinstance(stmt, str):
                events[stmt] = (active, pending)
                continue
            test, yes, no = stmt
            taken = {i for i in active if predicate(test, envs[i])}
            other = active - taken
            # A join PC or nested branch entry is not necessarily a marker. Do not guess its name.
            top = (no[0], other) if no and isinstance(no[0], str) else None
            walk(yes, taken, top if other else pending)
            walk(no, other, None if taken else pending)

    walk(tree, set(range(len(envs))), None)
    return events


def masks(stem, shared):
    if not re.search(r"掩码|栈顶|mask", stem, re.I):
        return
    raw = shared + "\n" + stem
    begin = re.search(r"\bif\s*\(", raw)
    if not begin:
        return
    header = raw[: begin.start()]
    code = raw[begin.start() :]
    if begin.start() < len(shared):
        code = shared[begin.start() :]
        header += "\n" + stem
    else:
        last = max(code.rfind("}"), code.rfind(";"))
        header += code[last + 1 :]
        code = code[: last + 1]
    info = re.sub(r"\s+", "", header)
    q = re.sub(r"\s+", "", stem)
    require(
        not re.search(
            r"初始掩码|初始.*未活跃|部分活跃|不活跃|提前退出|跳过|break|return|for\s*\(|while\s*\(|goto|//|/\*",
            raw,
        )
    )
    require(re.search("均活跃|全部活跃|全活跃|满warp|全部有效|全掩码", info, re.I))
    width = integer(r"(\d+)个?(?:lane|线程)(?!块|束)", info.lower())
    require(1 <= width <= 128)
    require(all(int(v) == width for v in re.findall(r"(?:warp|线程束)宽度?(?:为|=)?(\d+)", info, re.I)))
    left = bool(
        re.search(
            r"最左.{0,6}(?:lane|线程)0|从左到右.{0,6}(?:lane|线程)0|(?:lane|线程)0.{0,5}最左", info, re.I
        )
    )
    right = bool(
        re.search(
            r"最右.{0,6}(?:lane|线程)0|从右到左.{0,6}(?:lane|线程)0|(?:lane|线程)0.{0,5}最右", info, re.I
        )
    )
    require(left != right)
    names = lane_names(info, width)
    envs = [dict.fromkeys(names, i) for i in range(width)]
    tree = branch_tree(re.sub(r"\s+", "", code))
    events = trace_masks(tree, envs)
    target = extract(
        r"(?:执行|进入|到达)(?:标记|语句|指令)?([a-zA-Z_][a-zA-Z0-9_]*)(?:\(\))?(?:处|时|的|,)", q
    )
    active, pending = events[target]
    params = f"{width} 个 lane，lane 0 在{'左端' if left else '右端'}，当前位置 {target}。"

    def bits(group):
        out = "".join("1" if i in group else "0" for i in range(width))
        return out if left else out[::-1]

    proof = f"lane 0 在{'左' if left else '右'}，沿嵌套条件逐层筛选，退出分支时恢复父掩码。{target} 的活跃掩码为 {bits(active)}。"
    if "栈顶" in q:
        require(not re.search("假路径先|先执行假|当前.{0,5}(?:在栈内|计入栈)", info))
        require(pending and "栈外" in info and re.search("真路径先|先执行真", info))
        require(re.search("先压入?汇合.{0,6}再压入?.{0,8}假", info))
        pc, group = pending
        return composite(
            "simt-stack",
            "pending",
            (pc, bits(group)),
            proof + f"当前项在栈外，待执行假路径位于汇合项之上，故栈顶是 {pc}，掩码 {bits(group)}。",
            params=params + "真路径先执行，当前项在栈外。",
        )
    require(re.search("活跃掩码|活动掩码|active.?mask", q, re.I))
    return composite("simt-stack", "mask", bits(active), proof, params=params)


def grid_warps(q, s, w):
    if not w or not re.search(r"全网格|整个网格|所有线程块|总(?:共|计)", q):
        return
    if not re.search(r"多少个?(?:warp|线程束)|(?:warp|线程束)(?:的)?总数", q):
        return
    require(
        not re.search(
            "仅|除去|分歧|发散|不计|无效|不活跃|部分|驻留|调度|每轮|重组|完整的?束|忽略|执行指令|未满的?(?:warp|线程束)(?:有|共)|(?:warp|线程束)(?:不满|未满)|(?:多少|几)个?满(?:warp|线程束)",
            s,
        )
    )
    require(re.search("启动|一维网格", s))
    b = integer(r"(\d+)个?(?:线程)?块", s)
    t = integer(r"每个?(?:线程)?块(?:有|包含|含|启动)?(\d+)个?线程", s)
    require(b > 0 and 0 < t <= 1024)
    groups = ceil(t, w)
    return result(
        "grid",
        b * groups,
        f"每块独立分束，每块 ⌈{t}/{w}⌉={groups} 束。网格共有 {b}×{groups}={b * groups} 束。",
        "个warp",
    )


def simd_branch(q, s, w):
    """One full warp with two disjoint serial paths and an optional empty side."""
    if (
        not w
        or not re.search("利用率|simd效率|有效槽位占比", q)
        or not re.search("满warp|满线程束|完整warp", s)
    ):
        return
    require(
        re.search("两条路径串行|路径串行|串行发射", s)
        and not re.search("重组|重新打包|部分活跃|开销计入|含控制开销|多次判断|嵌套", s)
    )
    common = integer(r"(?:都|先|共同)?执行(\d+)条(?:公共|共同)指令", s)
    require(len(re.findall(r"(?:执行|发射)\d+条", s)) == 3)
    require(all(int(n) == w for n in re.findall(r"占(\d+)个?槽位", s)))
    if re.search(r"\d+个?(?:lane|线程)执行", s):
        k, yes, other, no = extract(
            r"(\d+)个?(?:lane|线程)执行(\d+)条(?:指令)?[,、](?:另有?|其余|其他)?(\d+)个?(?:lane|线程)?执行(\d+)条",
            s,
        )
        k, yes, other, no = map(int, (k, yes, other, no))
        require(k + other == w)
    else:
        yes = integer(r"(?:的线程|真分支|真路径)(?:执行|发射)(\d+)条指令", s)
        no = integer(r"(?:其余|其他|假)(?:的)?(?:线程|路径|分支)(?:执行|发射)(\d+)条指令", s)
        if re.search(r"lane号?能被", s):
            divisor = integer(r"lane号?能被(\d+)整除", s)
            require(divisor > 0)
            k = len(range(0, w, divisor))
        else:
            test = extract(r"if\(([^；;{}]{1,100}?)\)(?:的线程|真分支|真路径)", s)
            require(re.fullmatch(PRED, test))
            k = sum(predicate(test, {"lane": i}) for i in range(w))
    useful = w * common + k * yes + (w - k) * no
    slots = w * (common + (yes if k else 0) + (no if k < w else 0))
    require(slots > 0)
    return result(
        "simd",
        Fraction(100 * useful, slots),
        f"真、假路径分别有 {k} 和 {w - k} 个活跃 lane。有效线程指令 {w}×{common}+{k}×{yes}+{w - k}×{no}={useful}。只发射非空路径，共 {slots} 个槽，利用率 {useful}÷{slots}×100%。",
        "%",
    )
