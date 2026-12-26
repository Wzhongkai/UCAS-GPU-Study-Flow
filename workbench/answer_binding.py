"""Bind a computed *whole* answer to one option, preserving order, labels and leading zeros."""

import re
import unicodedata
from fractions import Fraction


def clean(text):
    return re.sub(r"[\s`]+", "", unicodedata.normalize("NFKC", text)).strip("。;").replace("→", "->")


# Parse a full option, never a substring (e.g. a matching warp but the wrong lane).
PAIRS = {
    "warp_lane": (
        r"(?:warp|线程束)(?:号|编号)?[=:]?(\d+)[,、和/](?:lane|束内编号)(?:号|编号)?[=:]?(\d+)",
        "warp {}，lane {}",
    ),
    "loop": (r"(\d+)轮[,、和/](\d+)(?:次|线程次)", "{} 轮，{} 次"),
    "tail": (
        r"(\d+)(?:个)?(?:warp|线程束|束)?[,、和/](?:空|剩|余空位|空位)?(\d+)(?:个)?(?:空位|位|槽位|个线程)?",
        "{} 个，空 {} 位",
    ),
    "counts": (r"(\d+)(?:个)?(?:warp|线程束|束)?(?:,|、|和|与|/)(\d+)(?:个)?(?:warp|线程束|束)?", "{} 和 {}"),
}


def parse(kind, text):
    raw = clean(text)
    if kind in PAIRS:
        if raw.startswith("(") and raw.endswith(")"):
            raw = raw[1:-1]
        m = re.fullmatch(PAIRS[kind][0], raw, re.I) or re.fullmatch(r"(\d+)[,、和/](\d+)", raw)
        if m:
            return tuple(map(int, m.groups()))
    elif kind == "mask" and re.fullmatch(r"[01]+", raw):
        return raw
    elif kind == "pending":
        m = re.fullmatch(r"([A-Za-z_]\w*?)(?:\(\))?[,、:/]([01]+)", raw.strip("()"))
        if m:
            return m.groups()
    elif kind == "node" and re.fullmatch(r"[A-Za-z_]\w*", raw):
        return raw
    elif kind == "edge":
        m = re.fullmatch(r"([A-Za-z_]\w*)->([A-Za-z_]\w*)", raw)
        if m:
            return m.groups()


def label(kind, value):
    if kind in PAIRS:
        return PAIRS[kind][1].format(*value)
    if kind == "pending":
        return "，".join(value)
    if kind == "edge":
        return " → ".join(value)
    return str(value)


def typed(p, ev):
    kind, value = ev["kind"], ev["value"]
    shown = label(kind, value)
    if not p or p["selectFalse"] or p["multiple"]:
        return "", shown
    keys = [(o["letter"], parse(kind, o["text"])) for o in p["options"]]
    if any(v is None for _, v in keys):
        return "", shown
    found = [k for k, v in keys if v == value]
    return (found[0] if len(found) == 1 else ""), shown


def fraction_choices(options, value, unit):
    """A bare fraction denotes a ratio, unlike the numeric part of a percentage."""
    if unit not in ("%", ""):
        return
    choices = [(opt["letter"], clean(opt["text"])) for opt in options]
    rational = r"\d{1,15}/[1-9]\d{0,14}"
    if not any(re.fullmatch(rational, text) for _, text in choices):
        return
    if not all(re.fullmatch(rational + r"|\d{1,15}(?:\.\d{1,8})?", text) for _, text in choices):
        return
    target = Fraction(value) / (100 if unit == "%" else 1)
    matches = [key for key, text in choices if Fraction(text) == target]
    return (matches[0] if len(matches) == 1 else ""), str(target)


def scalar(text, unit):
    raw = clean(text).lower().replace("字节", "b").replace("−", "-")
    if unit == "b":
        size = re.fullmatch(r"(\d{1,18}(?:\.\d{1,10})?)(KiB|MiB|GiB)", clean(text))
        if size:
            return Fraction(size[1]) * (1024 ** ("KMG".index(size[2][0]) + 1))
    suffix = {
        "个warp": r"(?:个?(?:warp|线程束)|个)",
        "个线程": r"(?:个?线程|个)",
        "个像素": r"(?:个?像素|个)",
        "个元素": r"(?:个?元素|个)",
        "段": r"(?:个?段|个?扇区)",
        "条指令": r"(?:条(?:warp)?指令|条)",
    }.get(unit, re.escape(unit))
    if suffix:
        raw = re.sub(suffix + r"$", "", raw)
    if re.fullmatch(r"[+-]?\d{1,18}(?:\.\d{1,10})?", raw):
        return Fraction(raw)


def edited(original, value, stem):
    """Use the displayed format, never infer a mask from an ordinary decimal alone."""
    for kind in [*PAIRS, "pending", "edge", "node", "mask"]:
        old = parse(kind, original)
        if old is None or label(kind, old) != original:
            continue
        if kind == "mask" and not re.search(r"掩码|mask", stem, re.I):
            continue
        new = parse(kind, value)
        if (
            new is None
            or (kind == "mask" and len(old) != len(new))
            or (kind == "pending" and len(old[1]) != len(new[1]))
        ):
            raise ValueError("请保留原结果的各个字段及掩码位数。")
        return dict(kind=kind, value=new, unit="")


def conclusion(d, proof):
    """Last-line check for an explicit, unique quantity in an unambiguous model conclusion."""
    p = d["p"]
    if not p or p["multiple"] or p["selectFalse"] or not proof or len(proof) > 12000:
        return
    if re.search(r"未确定|不能确定|不确定|可能|假如|假设|若|或者|推测|约为|[?？]|除外|错误|不正确", proof):
        return
    text = clean(proof.replace("**", ""))
    # Require a named result, not simply the last numeral in a derivation.
    pat = r"(?:最终结果为|答案为|合计(?:为)?|共(?:有)?|因此(?:为)?|所以(?:为)?|总计)(\d{1,12}(?:\.\d{1,6})?)(段|个warp|个线程|条指令|次|字节|b|轮|路|%)"
    matches = list(re.finditer(pat, text, re.I))
    if (
        len(matches) != 1
        or matches[0].end() != len(text)
        or matches[0].start()
        and text[matches[0].start() - 1] not in "。,:，→=)！"
    ):
        return
    number, unit = matches[0].groups()
    unit = unit.lower().replace("字节", "b")
    intent = {
        "段": "段",
        "个warp": "warp",
        "个线程": "线程",
        "条指令": "指令",
        "次": "次",
        "b": "字节|[kmg]?ib|\\bb\\b",
        "轮": "轮",
        "路": "路",
        "%": "率|比例|%",
    }
    goal = re.split(r"[。?？]", d["stem"].rstrip("。?？"))[-1]
    if not re.search(intent[unit], goal, re.I) or re.search(
        r"不|仅|不能|最多.*最少|改为|依次|分别|(?:ki|mi|gi|k|m|g)b", goal, re.I
    ):
        return
    values = [(o["letter"], scalar(o["text"], unit)) for o in p["options"]]
    if any(v is None for _, v in values):
        return
    found = [k for k, v in values if v == Fraction(number)]
    if len(found) == 1:
        return found[0], number + unit
