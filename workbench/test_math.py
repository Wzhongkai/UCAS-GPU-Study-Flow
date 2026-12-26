"""Tests for formula inputs, boundary cases and abstention."""

import unittest
from fractions import Fraction

from math_tools import simd, solve, warp_coordinates

BASE = (
    "有 41 个满 warp。所有线程先执行 7 条公共指令，随后每束恰有 3 个线程继续。"
    "这些线程跨束重新打包后再执行 12 条指令。两阶段合计 SIMD 利用率为多少（%）？"
)


class MathTests(unittest.TestCase):
    def test_warp_coordinate_coverage(self):
        for width in (16, 32, 64):
            for x, y, z in [(7, 5, 3), (18, 3, 2), (8, 4, 1), (32, 1, 1)]:
                coords = [(a, b, c) for c in range(z) for b in range(y) for a in range(x)]
                for wid in range(len(coords) // width + 2):
                    self.assertEqual(
                        warp_coordinates((x, y, z), wid, width), coords[wid * width : (wid + 1) * width]
                    )
        q = "线程块大小为 18×7，x 最快。warp 编号 2 涉及几种不同的局部行号？"
        self.assertEqual(solve(q)["value"], 3)
        for prefix in ["从 1 开始编号。", "有条件分支。", "有掩码。"]:
            self.assertIsNone(solve(prefix + q))

    def test_simd_punctuation_and_retention(self):
        compact = solve(BASE)
        self.assertEqual(compact, solve(BASE.replace("跨束重新打包", "跨束，重新打包")))
        keep = solve(BASE.replace("跨束重新打包后", "不跨束重组，仍按原束"))
        self.assertEqual(keep["value"], Fraction(100 * (32 * 7 + 3 * 12), 32 * (7 + 12)))
        self.assertGreater(compact["value"], keep["value"])

    def test_simd_boundaries(self):
        for groups in (1, 8, 39, 101):
            for active in (1, 5, 16, 32):
                # Independently count used tail slots by enumerating second-stage packets.
                lanes = list(range(groups * active))
                packets = len(lanes[::32])
                available = (groups * 3 + packets * 17) * 32
                used = groups * 32 * 3 + len(lanes) * 17
                self.assertEqual(
                    simd(groups, 3, active, 17, True)["value"],
                    Fraction(100 * used, available),
                )
        self.assertIsNone(simd(12, 3, 33, 17, True))

    def test_ambiguity(self):
        self.assertIsNone(solve(BASE.replace("跨束重新打包后", "是否发生重组未知，随后")))
        self.assertIsNone(solve(BASE.replace("3 个线程", "若干线程")))
        self.assertIsNone(solve(BASE, "warp 宽度未知"))
        self.assertIsNone(solve(BASE.replace("3 个线程", "3 个线程，有些束恰有 4 个线程")))

    def test_triton_exact_division(self):
        q = (
            "一维 Triton 网格处理 512 个元素，每个程序负责 128 个连续位置。"
            "程序数向上取整，末程序用掩码屏蔽不足部分。最后一个程序实际写入几个元素？"
        )
        self.assertEqual(solve(q)["value"], 128)
        self.assertEqual(solve(q.replace("512", "513"))["value"], 1)

    def test_halo_by_enumeration(self):
        q = (
            "在宽 4、高 6 的矩形图像上居中应用 7×7 核，保持输出大小不变，"
            "越界按零处理。跳过越界后乘法总数是？"
        )
        expected = sum(
            0 <= x + i < 4 and 0 <= y + j < 6
            for x in range(4)
            for y in range(6)
            for i in range(-3, 4)
            for j in range(-3, 4)
        )
        self.assertEqual(solve(q)["value"], expected)

    def test_bank_bounds(self):
        q = (
            "行主序共享数组 float buf[128][41]，32 个 bank，4 B 一字。整个 warp 的 lane k 读 "
            "buf[3*k+5][2]，每次访问的字均不同。求冲突路数？"
        )
        self.assertEqual(solve(q)["value"], 1)
        self.assertIsNone(solve(q.replace("128", "80")))

    def test_fft_odd_batch(self):
        q = (
            "一维实数 FFT 长度 23，只保存非负频率的非冗余半谱。对 3 组信号独立计算，"
            "每个复数占 8 字节，无对齐填充，总共多少字节？"
        )
        self.assertEqual(solve(q)["value"], 288)
        self.assertIsNone(solve(q.replace("无对齐填充", "每组按 64 字节对齐")))


if __name__ == "__main__":
    unittest.main()
