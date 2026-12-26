"""Independent enumerations, shuffled choices and abstention checks for the extra method cards."""

import itertools
import random
import unittest
from collections import defaultdict
from fractions import Fraction
from unittest.mock import patch

import answer_binding
import cfg_tools
import course_facts
import flow
import lesson_tools
import local_runtime as rt
import math_tools
from kernel_tools import expr


def ask(stem, opts, context="", **kw):
    raw = stem + "".join(f"\n{key}. {text}" for key, text in zip("ABCDEF", opts, strict=False))
    return flow.answer(
        dict(q=raw, shared=context, mode="rules", provider="local", **kw), rt.Job(lambda event: None)
    )


def value(q, ctx=""):
    ev = lesson_tools.solve(q, ctx)
    if ev is None:
        raise AssertionError((q, ctx))
    return ev["value"]


class Lanes(unittest.TestCase):
    def test_shape_and_lane(self):
        for x, y, z, w in [(7, 6, 2, 16), (25, 3, 1, 32), (4, 8, 5, 8)]:
            info = f"blockDim=({x},{y},{z})。warp 宽度 {w}。"
            coords = [(a, b, c) for c, b, a in itertools.product(range(z), range(y), range(x))]
            for tid in range(0, len(coords), 7):
                t = coords[tid]
                self.assertEqual(value(f"threadIdx={t}，其 warp 和 lane 编号是多少？", info), divmod(tid, w))
            for i in range(0, len(coords), w):
                q = f"warp 编号 {i // w} 执行 if(threadIdx.y >= 3)。进入真分支的线程数？"
                self.assertEqual(value(q, info), sum(b >= 3 for a, b, c in coords[i : i + w]))
        q = "blockDim=(3,4,2)，threadIdx=(3,1,0) 处的 warp 和 lane 编号？"
        self.assertIsNone(lesson_tools.solve(q))
        self.assertIsNone(lesson_tools.solve(q.replace("(3,1,0)", "(2,1,0)") + "从 1 开始。"))

    def test_per_warp_paths_and_partial_tail(self):
        for width in [8, 16, 32]:
            for total in [63, 90, 150]:
                for cut in [0, 7, 16, 53]:
                    s = f"一维线程块含 {total} 个线程，warp 宽 {width}，t=threadIdx.x。"
                    q = s + f"判断 t<{cut} || t>=69 时，多少个 warp 发生分歧？"
                    issued = 0
                    divergent = 0
                    for i in range(0, total, width):
                        packet = list(range(i, min(i + width, total)))
                        divergent += len({j < cut or j >= 69 for j in packet}) == 2
                        issued += 2 + 3 * (min(packet) < cut) + 5 * (max(packet) >= cut)
                    self.assertEqual(value(q), divergent)
                    q = (
                        s
                        + f"先执行 2 条公共指令，随后 t<{cut} 的路径有 3 条，其余路径有 5 条。发射多少条 warp 指令？"
                    )
                    self.assertEqual(value(q), issued)
        self.assertIsNone(lesson_tools.solve("一维线程块有 50 个线程，判断 x<3 时，多少个 warp 发散？"))

    def test_branch_utilization_and_grid_count(self):
        for w in (8, 32, 64):
            for d in (1, 3, 7):
                q = f"一个满 warp 有 {w} 个线程，每线程先执行 5 条公共指令，lane 能被 {d} 整除的线程执行 3 条指令，其他线程执行 8 条指令。两条路径串行发射，求 SIMD 利用率？"
                work = [5 + (3 if i % d == 0 else 8) for i in range(w)]
                expected = Fraction(100 * sum(work), w * (8 + 8 * (d > 1)))
                self.assertEqual(value(q), expected)
            for threads in (5, 48, 97):
                q = f"网格启动 17 个线程块，每块 {threads} 个线程，warp 宽度为 {w}，全网格总共多少个 warp？"
                self.assertEqual(value(q), 17 * len(range(0, threads, w)))
                self.assertIsNone(lesson_tools.solve(q + "不计尾束。"))

    def test_branch_counts_sum_to_width(self):
        for w, k in [(8, 2), (16, 7), (32, 24)]:
            q = f"完整 warp 宽度 {w}，先执行 6 条公共指令。{k} 个线程执行 2 条，另 {w - k} 个线程执行 7 条，串行发射。有效槽位占比为多少？"
            self.assertEqual(value(q), Fraction(100 * (k * 8 + (w - k) * 13), w * 15))
            self.assertIsNone(lesson_tools.solve(q.replace("另 " + str(w - k), "另 " + str(w - k + 1))))

    def test_named_lanes_and_counters(self):
        for name in ("linear_id", "widInWarp", "idx7"):
            q = f"完整的 warp 有 24 个线程，{name} 表示 lane 编号。求发射轮数以及实际执行的总次数。"
            code = f"for (int iter = 1; iter <= {name} % 4; iter++) {{ accumulate(); }}"
            self.assertEqual(value(q, code), (3, 36))
            self.assertIsNone(lesson_tools.solve(q, code.replace(name, "other")))
            self.assertIsNone(lesson_tools.solve(q.replace("lane 编号", "lane 编号+1"), code))

    def test_instruction_rounds(self):
        for w, step, mod in [(16, 2, 6), (32, 3, 7), (8, 2, 1)]:
            q = f"一个满 warp 有 {w} 个线程，i 为 lane 号。发射几轮、实际执行线程次数？"
            code = f"for(int j=1; j<=i%{mod};j+={step}){{ work(); }}"
            active = [sum(1 for t in range(w) if j <= t % mod) for j in range(1, mod + 1, step)]
            self.assertEqual(value(q, code), (sum(bool(n) for n in active), sum(active)))
            for bad in [
                code.replace("work();", "if(i) work();"),
                code.replace("work();", "work(); work();"),
                code.replace(f"+={step}", "+=0"),
            ]:
                self.assertIsNone(lesson_tools.solve(q, bad))

    def test_pack_uses_independent_domains(self):
        for b, w, n, k in [(3, 16, 5, 2), (6, 32, 8, 5), (7, 8, 3, 8)]:
            q = f"{b} 个块各含 {n} 个满 warp，每个原 warp 只有 {k} 个线程继续，warp 宽 {w}。"
            ask1 = "先跨块统一打包，再块内重组，最少束数分别是多少？"
            self.assertEqual(value(q + ask1), (len(range(0, b * n * k, w)), b * len(range(0, n * k, w))))
            q = f"{n} 个满 warp 各有 {k} 个线程继续，warp 宽 {w}。跨所有原 warp 重新打包，最少需要几个 warp，末束留几个空位？"
            self.assertEqual(value(q), (len(range(0, n * k, w)), (-n * k) % w))
            self.assertIsNone(lesson_tools.solve(q.replace("跨所有原 warp", "是否跨所有原 warp 未知")))

    def test_width_and_scope_are_cross_checked(self):
        for w in [16, 32, 64]:
            q = f"23 个完整的 {w} 线程 warp 先执行 7 条。每个原 warp 留下 4 个线程，"
            tail = "在所有原 warp 之间重新编组，再执行 11 条，求两段合计 SIMD 利用率。"
            num = 23 * (w * 7 + 4 * 11)
            den = w * (23 * 7 + len(range(0, 23 * 4, w)) * 11)
            self.assertEqual(math_tools.solve(q + tail)["value"], Fraction(100 * num, den))
            self.assertIsNone(math_tools.solve(q + tail, "warp 宽 8"))
            self.assertIsNone(math_tools.solve(q + tail + "保留原束。"))
        self.assertIsNone(math_tools.solve(q + tail.replace("所有原 warp 之间", "块内")))

    def test_mask_current_vs_pending(self):
        code = "if(a>=2){if((a&1)==0){Yes();}else{No();}Join();}else{Low();}End();"
        base = "教学 SIMT 栈。6 个 lane 初始均活跃，a 从 0 到 5。先压汇合项，再压假路径，真路径先执行。当前项在栈外。"
        q = "进入 Yes 时的栈顶位置和掩码？"
        for side, mask in [("左", "000101"), ("右", "101000")]:
            ctx = base + f"最{side}位表示 lane 0。\n" + code
            self.assertEqual(value(q, ctx), ("No", mask))
            self.assertEqual(value("执行 Join 时的活跃掩码？", ctx), "001111" if side == "左" else "111100")
            self.assertIsNone(lesson_tools.solve(q, ctx.replace("栈外", "栈内")))
            self.assertIsNone(lesson_tools.solve(q, ctx.replace("No();", "No(); return;")))
            self.assertIsNone(lesson_tools.solve(q, ctx.replace("真路径先", "假路径先")))
        self.assertIsNone(lesson_tools.solve(q, base + code))

    def test_expression_subset(self):
        self.assertEqual(expr("u%7", {"u": -8}), -1)
        self.assertEqual(expr("u&3", {"u": 10}), 2)
        for raw in ["run()", "u.v", "u[0]", "2**255", "1<<5", "[1]"]:
            with self.assertRaises((KeyError, ValueError)):
                expr(raw, {"u": 1})


class Accesses(unittest.TestCase):
    def test_literal_shared_storage(self):
        code = "__shared__ int foo[3][9][12];\n__shared__ int bar[7][5];"
        q = "每块中 int 占 4 字节。以下声明合计多少字节？"
        self.assertEqual(value(q, code), 4 * (3 * 9 * 12 + 7 * 5))
        for fragment in [
            code + "extern __shared__ int dynamic[];",
            code.replace("[7]", "[N]"),
            code.replace("bar", "foo"),
        ]:
            self.assertIsNone(lesson_tools.solve(q, fragment))

    def test_bank_width_wording(self):
        for label in ("bank，每个宽", "bank 每个宽度为", "bank 各宽", "bank，bank 宽"):
            ctx = f"行主序，16 个 {label} 4 B，warp 宽度 16。"
            q = "整个 warp 访问共享数组 float block[16][18]，读 block[lane][1] 的冲突路数为多少？"
            self.assertEqual(value(q, ctx), 2)
            self.assertIsNone(lesson_tools.solve(q, ctx + "每个 bank 宽 8 B。"))

    def test_count_distinct_per_bank_vs_all(self):
        ctx = "满 warp 含 16 个线程，8 个 bank，每个宽 4 字节，float 表。"
        for rep in [3, 7, 9]:
            q = f"共享数组 float data[64]，各 lane 读 data[lane%{rep}*4]。"
            self.assertEqual(value(q + "每个 bank 最多服务多少个不同字？", ctx), (rep + 1) // 2)
            self.assertEqual(value(q + "一共读取多少个不同的字？", ctx), rep)
            self.assertIsNone(lesson_tools.solve(q + "每个 bank 平均服务多少个不同字？", ctx))

    def test_broadcast_distinct_words_and_padding(self):
        for w, n in [(8, 8), (16, 8), (32, 32)]:
            base = f"满 warp 的 {w} 个 lane。共有 {n} 个 bank，每个 bank 宽 4 字节，支持广播。"
            for mod, step in [(1, 7), (5, 4), (7, 8), (16, 3)]:
                q = f"共享数组 int t[256]，读取 t[(lane % {mod})*{step}]，冲突路数？"
                bins = defaultdict(set)
                for lane in range(w):
                    idx = (lane % mod) * step
                    bins[idx % n].add(idx)
                self.assertEqual(value(q, base), max(len(v) for v in bins.values()))
                self.assertIsNone(lesson_tools.solve(q, base.replace("4 字节", "8 字节")))
            if w == n:
                q = f"共享数组 int t[{w}][12+PAD]，读取 t[lane][2]。无冲突最少 PAD？"
                self.assertEqual(value(q, base), 1)
                self.assertIsNone(lesson_tools.solve(q, base.replace("支持广播", "不支持广播")))
        self.assertIsNone(lesson_tools.solve("共享数组 int t[6]，读取 t[lane]，冲突路数？", base))

    def test_distinct_global_segments(self):
        for w, size in [(8, 16), (16, 32), (32, 64)]:
            base = f"满 warp 有 {w} 个线程，元素占 4 字节，数组 p 的基址按 128 字节对齐，段长按 {size} 字节段计。"
            for offset, stride in [(0, 1), (3, 3), (7, 18), (8, 0)]:
                q = f"各 lane 读 p[lane*{stride}+{offset}]，共涉及几个段？"
                addresses = [4 * (i * stride + offset) for i in range(w)]
                count = sum(
                    any(b <= a < b + size for a in addresses) for b in range(0, max(addresses) + 1, size)
                )
                self.assertEqual(value(q, base), count)
                self.assertIsNone(lesson_tools.solve(q, base.replace("128 字节", "8 字节")))
                self.assertIsNone(lesson_tools.solve(q, base.replace("数组 p", "数组 q")))

    def test_scalar_array_declarations(self):
        q = "lane k 读 values[4*k+3]，涉及几个 64 B 对齐段？"
        ctx = "16 个 lane 全部活跃，warp 宽度为 16。数组 values 为 double 类型，基址按 128 B 对齐。"
        self.assertEqual(value(q, ctx), 8)
        self.assertIsNone(lesson_tools.solve(q, ctx.replace("double", "double，元素占 4 字节")))
        self.assertIsNone(lesson_tools.solve(q, ctx.replace("16 个", "12 个")))
        self.assertIsNone(lesson_tools.solve(q, ctx.replace("values", "other")))

    def test_subwarp_and_offset(self):
        for a, b, stride, bias in [(0, 5, 2, 0), (3, 19, 7, 12), (1, 10, 10, 28), (2, 5, 31, 4)]:
            q = f"一个 warp 仅 lane {a} 到 {b} 活跃。lane j 读取 float 数组的 v[{stride}*j]，首地址在一个 32 B 扇区内偏移 {bias} B。触及几个扇区？"
            self.assertEqual(value(q), len({(bias + i * stride * 4) // 32 for i in range(a, b + 1)}))
            self.assertIsNone(lesson_tools.solve(q.replace("活跃", "不活跃")))
            self.assertIsNone(lesson_tools.solve(q.replace("偏移 " + str(bias), "偏移 36")))

    def test_image_warps_by_flattening(self):
        for width, height in [(41, 13), (70, 20), (18, 12), (11, 21)]:
            for bx, by in [(9, 4), (7, 5), (12, 10)]:
                q = f"{bx}×{by} 线程块覆盖宽 {width}、高 {height} 图像，网格向上取整，每线程处理一个像素。全网格有几个 warp 在界内判断时分歧？"
                count = 0
                for y in range(0, height, by):
                    for x in range(0, width, bx):
                        mask = [x + i < width and y + j < height for j in range(by) for i in range(bx)]
                        count += sum(len(set(mask[k : k + 32])) == 2 for k in range(0, len(mask), 32))
                self.assertEqual(value(q), count)
        self.assertIsNone(lesson_tools.solve(q.replace("分歧", "不分歧")))

    def test_nonsquare_window_needs_axis_labels(self):
        for x, y, w, h in [(13, 18, 2, 6), (5, 9, 4, 3), (10, 4, 1, 7)]:
            for side, dx, dy in [("水平", x, 0), ("垂直", 0, y)]:
                q = f"二维卷积，单位步长。内部输出块高 {y}、宽 {x}，{side}紧挨。卷积核高 {h}、宽 {w}。共同加载的输入数？"
                a = {(i, j) for i in range(x + w - 1) for j in range(y + h - 1)}
                self.assertEqual(value(q), len(a & {(i + dx, j + dy) for i, j in a}))
                self.assertIsNone(lesson_tools.solve(q.replace(f"卷积核高 {h}、宽 {w}", f"{h}×{w} 卷积核")))

    def test_overlap_horizontal_and_vertical(self):
        for x, y, k in [(4, 9, 3), (7, 5, 5), (10, 3, 1)]:

            def pixels(a, b, x=x, y=y, k=k):
                return {
                    (a + i + u, b + j + v)
                    for i in range(x)
                    for j in range(y)
                    for u in range(k)
                    for v in range(k)
                }

            for direction, dx, dy in [("左右", x, 0), ("上下", 0, y)]:
                q = f"二维卷积，单位步长、{k}×{k} 窗口。两个内部输出块宽 {x}、高 {y}，{direction}相邻，共同加载多少个输入像素？"
                self.assertEqual(value(q), len(pixels(0, 0) & pixels(dx, dy)))
                self.assertIsNone(lesson_tools.solve(q.replace("单位步长", "步长=2")))

    def test_operand_reuse_and_inconsistent_tiles(self):
        for rows, cols in [(3, 8), (18, 13), (37, 22)]:
            for matrix, n in [("A", cols), ("B", rows)]:
                q = f"矩阵乘的输出子块大小为 {rows} 行 {cols} 列。每线程负责一个输出，{matrix} 子块中每个元素由几个输出线程使用？"
                self.assertEqual(value(q), n)
                self.assertIsNone(lesson_tools.solve(q + f"并加载 A 的 {rows + 1}×6 子块。"))
                self.assertIsNone(lesson_tools.solve(q.replace("一个输出", "两个输出")))

    def test_last_tile_uses_both_axes(self):
        for w, h, x, y in [(51, 30, 9, 7), (40, 64, 8, 8), (15, 29, 17, 3)]:
            info = f"图像高 {h}、宽 {w}，blockDim=({x},{y},1)。最小覆盖，每个线程对应一个像素。"
            count = sum(i // x == (w - 1) // x and j // y == (h - 1) // y for j in range(h) for i in range(w))
            for which in ("最后一行最后一列", "末列与末行", "右下角"):
                self.assertEqual(value(which + "块的有效线程数？", info), count)
            self.assertIsNone(lesson_tools.solve("右下角的有效线程数？", info.replace(",1)", ",2)")))
            self.assertIsNone(lesson_tools.solve("末行的有效线程总数？", info))

    def test_exact_multiple_corner(self):
        for w, h in [(18, 24), (29, 19), (13, 9)]:
            q = f"用 6×4 线程块最小覆盖宽 {w}、高 {h}，每线程负责一个像素。角块有效线程数？"
            valid = sum(
                1 for x in range(w) for y in range(h) if x // 6 == (w - 1) // 6 and y // 4 == (h - 1) // 4
            )
            self.assertEqual(value(q), valid)
            self.assertEqual(value(q.replace("有效", "无效")), 24 - valid)
        for matrix, k in [("A", 13), ("B", 9)]:
            q = f"矩阵乘的 9 行、13 列输出，按每线程负责一个输出。每个 {matrix} 元素由多少个输出线程使用？"
            self.assertEqual(value(q), k)


class AdditionalEvidence(unittest.TestCase):
    def test_register_sets(self):
        for i in (1, 5, 30):
            first = f"R{i}=R{i + 1}+R{i + 2}"
            for second, expected in [
                (f"R{i + 7}=R{i}*R{i + 6}", "RAW"),
                (f"R{i + 1}=R{i + 3}-R{i + 4}", "WAR"),
                (f"R{i}=R{i + 7}*R{i + 8}", "WAW"),
            ]:
                q = f"先执行 {first} 再执行 {second}，存在何种依赖？"
                self.assertEqual(value(q), expected)
                opts = ["WAR", "RAW", "WAW", "RAR"]
                self.assertEqual(ask(q, opts)["pick"], "ABCD"[opts.index(expected)])
        for q in [
            "先 R1=R2 再 R2=R1 的相关？",
            "先 R0=R2 再 R4=R2，相关？",
            "先 R1=R2 再 R3=R1，重命名后依赖？",
        ]:
            self.assertIsNone(lesson_tools.solve(q))

    def test_matrix_traffic_with_partition(self):
        for m, n, k, dtype, size in [
            (9, 10, 20, "float", 4),
            (8, 15, 16, "FP16", 2),
            (32, 28, 44, "FP64", 8),
        ]:
            q = f"矩阵乘输出块负责 {m}×{n} 个 {dtype} 输出，K 维为 {k}，分为 4 轮。每轮输入各读一次，C 初值为 0，每输出仅写一次。全局读写总量？"
            read = sum(m * (k // 4) + n * (k // 4) for _ in range(4))
            self.assertEqual(value(q), size * (read + m * n))
            self.assertIsNone(lesson_tools.solve(q.replace("一次", "两次")))
        self.assertEqual(answer_binding.scalar("1.75 KiB", "b"), 1792)
        self.assertEqual(answer_binding.scalar("2 MiB", "b"), 2 * 1024**2)
        self.assertIsNone(answer_binding.scalar("2 KB", "b"))

    def test_fraction_units_and_duplicates(self):
        opts = [dict(letter=k, text=v) for k, v in zip("ABC", ["3/8", "5/9", "1"], strict=True)]
        self.assertEqual(answer_binding.fraction_choices(opts, Fraction(500, 9), "%"), ("B", "5/9"))
        self.assertEqual(answer_binding.fraction_choices(opts, 100, "%"), ("C", "1"))
        self.assertIsNone(answer_binding.fraction_choices(opts, 1, "b"))
        opts[0]["text"] = "10/18"
        self.assertEqual(answer_binding.fraction_choices(opts, Fraction(500, 9), "%")[0], "")
        opts[0]["text"] = "1/0"
        self.assertIsNone(answer_binding.fraction_choices(opts, 1, "%"))

    def test_unique_bytes_and_adjacent_scalars(self):
        ctx = "一个 warp 的 lane i 读 a[i/4]，a 为 float 数组，首地址在 16 B 段内偏移 8 B。"
        q = ctx + "按不同字节计算，利用率为多少？"
        self.assertEqual(value(q), Fraction(200, 3))
        self.assertEqual(ask(q, ["1", "1/3", "2/3", "1/4"])["pick"], "C")
        self.assertIsNone(lesson_tools.solve(q.replace("按不同字节计算，", "")))
        for count, word, size, offset in [(12, "double", 8, 8), (13, "int", 4, 12), (4, "half", 2, 0)]:
            q = f"{count} 个线程各读一个连续 {word}，首址比某 16 B 段的起点高 {offset} B。涉及几段？"
            ids = {(t + offset) // 16 for t in range(count * size)}
            self.assertEqual(value(q), len(ids))

    def test_row_buffer_and_k_tail_facts(self):
        for seq in ["AAAA", "ABCA", "ABCBCB", "QQPSSTSSR"]:
            s = f"同一 DRAM bank 初始关闭，开页，{len(seq)} 个读请求的行号为 " + ",".join(seq)
            facts = course_facts.evidence(s, "")["proof"]
            hits = sum(a == b for a, b in zip(seq, seq[1:], strict=False))
            self.assertIn(f"{len(seq) - hits} 次行激活、{hits} 次行命中", facts)
            self.assertNotIn("重排", facts)
            self.assertIsNone(course_facts.evidence(s.replace("关闭", "打开"), ""))
        for k in (1, 9, 10, 19, 32):
            facts = course_facts.evidence(f"分块矩阵乘 K={k}，块宽 9，最后一轮补零。", "")["proof"]
            expected = len(list(range(k))[((k - 1) // 9) * 9 :])
            self.assertIn(f"有 {expected} 个真实值、{9 - expected} 个补齐", facts)
            self.assertNotIn("选项", facts)

    def test_intermediate_facts_do_not_choose_letters(self):
        q = "（多选）图像宽 17、高 9，每块 8×4 个线程，每线程一个像素，最小覆盖。右下角哪些说法正确？\nA. 检查甲\nB. 检查乙\nC. 检查丙"
        events = []
        with (
            patch.object(flow, "role_pass", return_value=({}, None)),
            patch.object(flow.rag, "hybrid_find", return_value=[]),
            patch.object(flow.server, "question_context", return_value={"context": "evidence"}),
            patch.object(flow, "original_response", return_value=flow.outcome("AC", "x", "test")) as original,
        ):
            r = flow.answer(dict(q=q, provider="local"), rt.Job(events.append))
        self.assertEqual(r["pick"], "AC")
        given = original.call_args.args[2]["lesson_evidence"]
        self.assertNotIn("检查甲", given)
        self.assertIn("有效 1 个线程", given)
        self.assertIn(given, next(e["note"] for e in events if e["event"] == "snapshot" and e["step"] == 5))


class ScopeGuards(unittest.TestCase):
    def test_changed_layout_or_participation_defers(self):
        q = "线程块 17×3，threadIdx=(5,2)，warp 宽16，线程的 warp 编号和 lane 号分别是多少？"
        self.assertEqual(value(q), (2, 7))
        for modifier in ("列优先", "z 维最快", "编号从一开始", "仅半数线程活跃", "x 最后变化"):
            with self.subTest(modifier=modifier):
                self.assertIsNone(lesson_tools.solve(q, modifier))

    def test_changed_coverage_and_sparse_output(self):
        shared = "图像宽29、高25，线程块12×7，采用最小覆盖。每线程处理一个像素。"
        self.assertEqual(value("右下角块有几个有效线程？", shared), 20)
        for change in ["额外添加边界块", "坐标有平移", "先做了转置"]:
            self.assertIsNone(lesson_tools.solve("右下角块有几个有效线程？", shared + change))
            self.assertIsNone(course_facts.evidence("右下角块有哪些说法成立？", shared + change))
        base = "矩阵乘的输出块为 3 行 7 列，每线程负责一个输出。"
        self.assertEqual(value("每个 B 元素由多少个输出线程复用？", base), 3)
        for modifier in ["稀疏", "上三角", "仅计算一列", "裁剪"]:
            self.assertIsNone(lesson_tools.solve("每个 B 元素由多少个输出线程复用？", base + modifier))

    def test_complementary_counts_do_not_inherit_the_positive_result(self):
        q = "每块 10×10。图像宽24、高26，每线程负责一个像素，网格最小覆盖。角块有多少越界线程？"
        self.assertEqual(value(q), 76)
        for neg in ("不", "未", "没有"):
            self.assertIsNone(lesson_tools.solve(q.replace("越界", neg + "越界")))
        s = "一维块内有 109 个线程，判断 if (threadIdx.x < 37)。"
        self.assertEqual(value("几个 warp 发生分歧？", s), 1)
        for bad in ["不会出现分歧", "无分歧", "发散次数为零"]:
            self.assertIsNone(lesson_tools.solve(f"几个 warp {bad}？", s))

    def test_ambiguous_scope_uses_the_existing_model_path(self):
        stem = "图像宽15、高29，线程块8×8，网格最小覆盖，每线程负责一个像素。末块有多少不越界的线程？"
        q = stem + "\nA. 29\nB. 35\nC. 64"
        with (
            patch.object(flow, "role_pass", return_value=({}, None)) as tag,
            patch.object(flow.rag, "hybrid_find", return_value=[]) as rag,
            patch.object(flow.server, "question_context", return_value={"context": "evidence"}),
            patch.object(
                flow, "original_response", return_value=flow.outcome("B", "model", "test")
            ) as original,
        ):
            out = flow.answer(dict(q=q, provider="local"), rt.Job(lambda event: None))
        tag.assert_called_once()
        rag.assert_called_once()
        original.assert_called_once()
        self.assertEqual(out["route"], "test")


class ControlFlow(unittest.TestCase):
    graph = "给定控制流图，入口为 Start，出口为 End。\nStart -> H\nH -> Body, End\nBody -> U,V\nU -> T\nV -> T\nT -> H"

    def test_modified_graph_or_several_targets_are_not_one_value(self):
        self.assertEqual(value("U 的直接支配节点（idom(U)）是？", self.graph), "Body")
        for q in [
            "请分别求 idom(T) 和 ipdom(Body)。",
            "U 的直接支配节点（ipdom(U)）是？",
            "idom(Body) 与 T 的直接支配节点相同吗？",
            "删除一条边后，图中有几条有向边？",
        ]:
            self.assertIsNone(lesson_tools.solve(q, self.graph))

    def test_direct_dominance_and_backedge(self):
        self.assertEqual(value("idom(T) 是什么？", self.graph), "Body")
        self.assertEqual(value("Body 的直接后支配节点是？", self.graph), "T")
        self.assertEqual(value("按支配定义，哪条是回边？", self.graph), ("T", "H"))
        self.assertEqual(value("图中有几条有向边？", self.graph), 8)
        self.assertEqual(
            value("图中有几条有向边？", self.graph.replace("\n", "边如下：", 1).replace("\n", ",")), 8
        )
        for bad in ["\nU -> T", "\nA -> B", "\nU -> ?", "\nU -> U2", "\nEnd -> Start", "\nX => H"]:
            self.assertIsNone(lesson_tools.solve("idom(T) 是什么？", self.graph + bad))

    def test_dom_matches_independent_path_intersection(self):
        rng = random.Random(318)
        for n in range(3, 10):
            for _ in range(12):
                edges = {(i, i + 1) for i in range(n - 1)}
                edges.update((i, j) for i in range(n - 1) for j in range(i + 2, n) if rng.random() < 0.4)
                succ = {i: {v for u, v in edges if u == i} for i in range(n)}
                pred = {i: {u for u, v in edges if v == i} for i in range(n)}

                def paths(start, target, table):
                    if start == target:
                        return [{start}]
                    return [p | {start} for j in table[start] for p in paths(j, target, table)]

                for start, neighbors, prev in [(0, succ, pred), (n - 1, pred, succ)]:
                    dom = cfg_tools.dominators(prev, start)
                    for target in neighbors:
                        self.assertEqual(dom[target], set.intersection(*paths(start, target, neighbors)))

    def test_multi_checks_each_statement_and_rejects_unknowns(self):
        q = "（多选）关于图的叙述，哪些正确？"
        choices = ["T 支配 Body", "T 后支配 U", "Body 支配 T", "H 直接支配 T"]
        for i in range(4):
            opts = choices[i:] + choices[:i]
            expected = "".join(a for a, o in zip("ABCD", opts, strict=True) if o in choices[1:3])
            res = ask(q, opts, self.graph)
            self.assertEqual(res["pick"], expected)
        for change in ["Body 可能循环", "R 支配 T"]:
            self.assertFalse(ask(q, choices[:3] + [change], self.graph)["pick"])
        self.assertFalse(ask(q.replace("正确", "错误"), choices, self.graph)["pick"])


class Binding(unittest.TestCase):
    def test_node_names_on_their_own_line(self):
        for names in itertools.permutations("ABHQ"):
            raw = "（单选）求支配节点？\n" + "\n\n".join(
                k + "\n" + v for k, v in zip("ABCD", names, strict=True)
            )
            parsed = flow.prepare(raw)["p"]
            self.assertEqual([opt["text"] for opt in parsed["options"]], list(names))
        raw = "列出节点集合\nA\nB\nC\nD\nE\nF"
        self.assertEqual(flow.clean_options(raw), raw)
        code = "（单选）选择写法？\nA\nfoo();\nB\nbar();\nC\nreturn;"
        self.assertEqual(flow.clean_options(code), code)

    def test_pair_permutations_and_nonunique(self):
        q = "线程块尺寸 (10,6,1)，warp 宽度 16，threadIdx=(5,4,0)，warp、lane 编号分别是多少？"
        choices = ["warp 1，lane 13", "warp 2，lane 11", "warp 2，lane 13", "warp 1，lane 11"]
        for opts in itertools.permutations(choices):
            self.assertEqual(ask(q, opts)["pick"], "ABCD"[opts.index(choices[2])])
        self.assertEqual(ask(q, choices[:3] + ["(2,13)"])["status"], "review")

    def test_keep_mask_and_tuple_on_manual_edit(self):
        raw = "单选 掩码？\nA. 0011\nB. 0110\nC. 0001"
        self.assertEqual(flow.revise(dict(q=raw, original="0011", value="0110", rebind=True))["pick"], "B")
        with self.assertRaises(ValueError):
            flow.revise(dict(q=raw, original="0011", value="11", rebind=True))
        raw = "单选 循环？\nA. 8 轮，9 次\nB. 9 轮，8 次\nC. 7 轮，9 次"
        r = flow.revise(dict(q=raw, original="8 轮，9 次", value="9轮,8次", rebind=True))
        self.assertEqual((r["pick"], r["status"]), ("B", "done"))
        raw = "单选 数值？\nA. 1000\nB. 1234"
        self.assertEqual(flow.revise(dict(q=raw, original="1000", value="1234", rebind=True))["pick"], "B")

    def test_proof_hint_only_for_an_unambiguous_matching_quantity(self):
        q = "（单选）需要几个段？\nA. 2\nB. 3\nC. 4"
        d = flow.prepare(q)
        proof = "覆盖了两个完整段及一个尾段，共 3 段。"
        self.assertEqual(answer_binding.conclusion(d, proof), ("B", "3段"))
        for bad in [
            "先读取 3 段。",
            "可能共 3 段。",
            "共 3 段，另一种情况共 2 段。",
            "共 3 次。",
            "不共 3 段。",
            "共 3 段？",
        ]:
            self.assertIsNone(answer_binding.conclusion(d, bad))
        for raw in [q.replace("单选", "多选"), q.replace("2", "3"), q.replace("A. 2", "A. 2 字节")]:
            self.assertIsNone(answer_binding.conclusion(flow.prepare(raw), proof))
        self.assertIsNone(answer_binding.scalar("3 个线程", "个warp"))

    def test_text_hint_does_not_rewrite_a_model_answer(self):
        q = "（单选）本题要几个段？\nA. 6\nB. 5\nC. 4"
        events = []
        with patch.object(flow.engine, "generate", return_value="按假定起点去重，共 5 段。\n最终答案 A"):
            out = flow.original_response(rt.Job(events.append), flow.prepare(q), {"context": "data"})
        self.assertEqual(out["pick"], "A")
        self.assertEqual(out["status"], "done")
        self.assertTrue(any(e["event"] == "notice" and "对应 B" in e["text"] for e in events))

    def test_new_card_preserves_local_extraction_and_rag(self):
        q = "blockDim=(8,5,1)，warp 宽 16。threadIdx=(2,3,0) 的 warp 和 lane 编号是多少？\nA. (1,10)\nB. (1,2)"
        events = []
        order = []
        real = lesson_tools.solve

        def calc(*args):
            order.append("calc")
            return real(*args)

        def tag(*args):
            order.append("fields")
            return {"主题": "线程与网格"}, None

        def hits(*args, **kwargs):
            order.append("rag")
            return []

        with (
            patch.object(flow, "role_pass", side_effect=tag),
            patch.object(flow.rag, "hybrid_find", side_effect=hits),
            patch.object(flow.lesson_tools, "solve", side_effect=calc),
        ):
            out = flow.answer(dict(q=q, provider="local"), rt.Job(events.append))
        note = next(e["note"] for e in events if e["event"] == "snapshot" and e["step"] == 5)
        self.assertIn("验算采用的参数", note)
        self.assertIn("(8, 5, 1)", note)
        self.assertEqual(order, ["fields", "rag", "calc"])
        self.assertEqual([e["step"] for e in events if e["event"] == "snapshot"], list(range(1, 9)))
        self.assertEqual(out["pick"], "A")
        self.assertIn(
            "calc-warp-lane", {c["id"] for e in events if e["event"] == "sources" for c in e["items"]}
        )
