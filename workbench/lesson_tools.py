"""Bounded, post-retrieval checks. A missing or conflicting condition leaves the model in charge."""

import re
import unicodedata

import access_tools
import cfg_tools
import course_facts
import warp_tools
from math_tools import warp_width


def solve(stem, shared="", parsed=None):
    if not stem or len(stem) + len(shared) > 10000 or (parsed and parsed["selectFalse"]):
        return
    signs = str.maketrans({"−": "-", "≤": "<=", "≥": ">=", "≠": "!=", "∗": "*", "～": "~"})
    stem, shared = (unicodedata.normalize("NFKC", t).translate(signs) for t in (stem, shared))
    raw = stem + "\n" + shared
    if re.search(
        r"//|/\*|__global__|<<<|__aicore__|tl\.program_id|(?<!\d)\d{10,}|假设不|以下错误|不正确|除外|并非|不一定|无法确定|未知|不确定|改成|替换",
        raw,
        re.I,
    ):
        return
    q, s = (re.sub(r"[\s`]+", "", t.lower()).replace("×", "x") for t in (stem, raw))
    try:
        if re.search("控制流图|直接支配|后支配|支配关系|cfg", s):
            return cfg_tools.solve(stem, shared, parsed)
        if parsed and parsed["multiple"]:
            return
        if re.search(r"\d+\.\d+|负数|改用|依次改|忽略末束|向下取整", s):
            return
        if re.search(r"改为|两种情况", s):
            # The one supported change is a comparison of repacking scopes.
            if not ("块内" in s and re.search("跨块|跨线程块|块之间|全局", s)):
                return
            return warp_tools.packed(q, s, warp_width(s))
        if re.search(r"掩码|栈顶|mask", q) and "if(" in s:
            return warp_tools.masks(stem, shared)
        width = warp_width(s)
        for check in (
            course_facts.dependencies,
            warp_tools.packed,
            warp_tools.simple_loop,
            warp_tools.simd_branch,
            access_tools.image_divergence,
            warp_tools.grid_warps,
            warp_tools.mapping,
            access_tools.banks,
            access_tools.segments,
            access_tools.corner,
            access_tools.tile_traffic,
            access_tools.tiled,
            access_tools.static_storage,
        ):
            value = check(q, s, width)
            if value:
                return value
    except (ValueError, KeyError, ZeroDivisionError, SyntaxError, RecursionError, OverflowError):
        # A fragment outside the supported grammar is not an answer.
        return
