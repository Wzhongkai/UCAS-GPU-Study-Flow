import unittest
from fractions import Fraction

from kernel_tools import solve


class StaticKernelTests(unittest.TestCase):
    def test_declarations_respect_types_and_padding(self):
        q = "两个共享数组在一个块中合计占用多少字节？"
        template = "模板实参 L={length}、P={pad}。\n__global__ void stage() {{ __shared__ float x[L][L+P]; __shared__ double y[L]; }}"
        for length, pad in [(16, 1), (17, 3), (33, 0), (18, 6)]:
            shared = template.format(length=length, pad=pad)
            r = solve(q, shared)
            self.assertEqual(r["value"], 4 * length * (length + pad) + 8 * length)
            self.assertEqual(r["unit"], "b")
        self.assertIsNone(solve(q, template.format(length=16, pad=1).replace("L=16", "L=16、L=17")))
        self.assertIsNone(solve(q, template.format(length=16, pad=1).replace("L+P", "f()")))
        self.assertIsNone(
            solve(
                q,
                template.format(length=16, pad=1).replace(
                    "__shared__ double y[L]", "extern __shared__ double y[]"
                ),
            )
        )

    def test_reduction_uses_iteration_entry_size_and_real_warp(self):
        q = "把各轮中在 tid < remain - next 处分歧的 warp 数相加，总共是多少？"
        code = """
        __global__ void fold(int n) {
            __shared__ int buf[144];
            int tid = threadIdx.x;
            int remain = n;
            while (remain > 1) {
                int next = (remain + 1) / 2;
                if (tid < remain - next) buf[tid] += buf[tid + next];
                __syncthreads();
                remain = next;
            }
        }
        """
        for n, w in [(128, 32), (129, 16), (144, 32), (100, 8), (1, 32)]:
            shared = f"只启动一块，块内有 144 个线程，传入 n={n}。warp 宽 {w}。" + code
            count = 0
            live = list(range(n))
            while len(live) > 1:
                active = len(live[1::2])
                for i in range(0, 144, w):
                    yes = [j < active for j in range(i, min(i + w, 144))]
                    count += any(yes) and not all(yes)
                live = live[::2]
            self.assertEqual(solve(q, shared)["value"], count)
            self.assertIsNone(solve(q, shared.replace("remain = next", "remain = next - 1")))

    def test_nested_predicate_keeps_number_roles(self):
        code = """
        只启动一个含 64 个线程的块。
        __global__ void fn(int* out) {
            int lane=threadIdx.x;
            int v=0;
            if(lane>=9 && lane<41){ v+=1; if(lane%7==3) v*=2; }
            out[lane]=v;
        }
        """
        q = "内层乘法指令的线程掩码中，共有多少个位为 1？"
        self.assertEqual(solve(q, code)["value"], 5)
        self.assertIsNone(solve(q, code.replace(" && ", " || ")))

    def test_nested_predicate_rejects_modified_lane_or_control_flow(self):
        q = "内层乘法的掩码有多少个位为 1？"
        base = """
        只启动一个含 64 个线程的块。
        __global__ void fn(int* out) {
            int tid = threadIdx.x;
            int v = out[tid];
            if (tid >= 9 && tid < 41) {
                v += 1;
                if (tid % 7 == 3) v *= 2;
            } else { v -= 1; }
            out[tid] = v;
        }
        """
        self.assertEqual(solve(q, base)["value"], 5)
        for old, new in (
            ("int tid =", "if (threadIdx.x < 20) return; int tid ="),
            ("int v =", "tid = (tid + 1) % 16; int v ="),
            ("if (tid >=", "if (tid < 20) return; if (tid >="),
            ("v += 1;", "v += 1; ++tid;"),
            ("v += 1;", "v += 1; if (tid >= 10) return;"),
        ):
            with self.subTest(new=new):
                self.assertIsNone(solve(q, base.replace(old, new)))

    def test_reduction_rejects_unguarded_entry_changes(self):
        q = "把各轮中在 tid < remain - next 处分歧的 warp 数相加，总共是多少？"
        base = """
        块内有 144 个线程，传入 n=129。warp 宽 32。
        __global__ void fn(const int* data, int n) {
            __shared__ int buf[144];
            int tid = threadIdx.x;
            buf[tid] = (tid < n) ? data[tid] : 0;
            __syncthreads();
            int remain = n;
            while (remain > 1) {
                int next = (remain + 1) / 2;
                if (tid < remain - next) buf[tid] += buf[tid + next];
                __syncthreads();
                remain = next;
            }
        }
        """
        self.assertIsNotNone(solve(q, base))
        for insertion in ("if (tid >= 17) return;", "tid = 0;", "--n;"):
            with self.subTest(insertion=insertion):
                self.assertIsNone(solve(q, base.replace("int remain", insertion + " int remain")))

    def test_exact_fraction_for_average(self):
        shared = """
        模板实参 W=17、H=12、RX=2、RY=1、PAD=3。线程块为 (17,12)。
        __global__ void f(float* src, float* mask) {
            __shared__ float tile[H][W+PAD];
            int x=threadIdx.x,y=threadIdx.y;
            if (x>=RX && x<W-RX && y>=RY && y<H-RY) {
                float acc=0;
                for(int v=-RY; v<=RY; ++v)
                  for(int u=-RX; u<=RX; ++u)
                    acc+=tile[y+v][x+u]*mask[0];
            }
        }
        """
        q = "把卷积循环内对 tile 的读取次数平摊到所有已分配单元，平均每个单元被读多少次？"
        self.assertEqual(solve(q, shared)["value"], Fraction(13 * 10 * 15, 12 * 20))
        self.assertIsNone(solve(q, shared.replace("(17,12)", "(16,12)")))


if __name__ == "__main__":
    unittest.main()
