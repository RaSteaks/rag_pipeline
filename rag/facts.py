"""Extract evidence-bound facts. Never borrow a value from another sentence or table row."""

import re
from decimal import Decimal
from itertools import islice

from .queries import normalize

PROJECT = re.compile(
    r"(?<![a-z0-9])([a-z0-9][a-z0-9_.-]{0,35})\s*项目|(?:项目|project)\s*[:：]?\s*([a-z0-9][a-z0-9_.-]{0,35})\b",
    re.IGNORECASE,
)
DELIVERABLE = {
    "master": re.compile(r"母版|母带|\bmaster\b", re.IGNORECASE),
    "proxy": re.compile(r"代理文件|审片|代理素材|\bprox(?:y|ies)\b", re.IGNORECASE),
}
UNKNOWN = re.compile(
    r"未确定|待定|尚未|未指定|没有明确|待确认|另行通知|\btbd\b|not (?:yet )?(?:set|specified|confirmed)",
    re.IGNORECASE,
)
NEGATIVE = re.compile(
    r"不得|不能|禁止|不允许|不支持|不使用|不采用|不可|不可用|并非|不是|\b(?:not|never|forbidden)\b",
    re.IGNORECASE,
)
CONDITIONAL = re.compile(
    r"仅当|除非|如果|若|有条件|可能|建议|可选|(?:only )?\bif\b|unless|optional|may\b", re.IGNORECASE
)
FIELDS = {
    "audio_sample_rate": r"采样率|取样率|sample\s*rate",
    "video_codec": r"视频编码|编码格式|视频格式|编解码器|codec",
    "resolution": r"分辨率|画幅尺寸|resolution",
    "frame_rate": r"帧率|帧频|frame\s*rate|\bfps\b",
    "bit_depth": r"位深|量化位数|bit\s*depth",
    "bit_rate": r"码率|比特率|bit\s*rate",
}
LABELS = dict(zip(FIELDS, ("音频采样率", "视频编码", "分辨率", "帧率", "位深", "码率"), strict=True))
MAX_FACTS = 64
# Keep numeric commas inside the value. An invalid grouping must not turn
# the digits after the last comma into an independent measurement.
NUMBER = r"(?<![\d.,])((?:\d{1,3}(?:,\d{3}){1,2}|\d{1,9})(?:\.\d{1,6})?)\s*"
PATTERNS = {
    "audio_sample_rate": NUMBER + r"(khz|hz|千赫兹?|赫兹)",
    "frame_rate": NUMBER + r"(fps|帧/秒|帧每秒)",
    "resolution": r"(\d{2,5})\s*[x×*]\s*(\d{2,5})",
    "bit_depth": NUMBER + r"[- ]?(bits?|位)",
    "bit_rate": NUMBER + r"(gbps|mbps|kbps|bps|[gmk]bit/s)",
    # ASCII boundaries allow Chinese prose next to a codec but reject
    # fragments of API names (libavcodec) and unrelated versions (H.2640).
    "video_codec": (
        r"(?<![a-z0-9_])(?:(?:apple\s+)?prores\s*"
        r"(?:4444(?:\s*xq)?|422(?:\s*(?:hq|lt|proxy))?|raw(?:\s*hq)?)"
        r"|dnxhr(?:\s*(?:hqx|hq|lb|sq|444))?|h\.?26[45]|hevc|avc|av1)(?![a-z0-9_]|\.\d)"
    ),
}
VALUES = {key: re.compile(value, re.IGNORECASE) for key, value in PATTERNS.items()}
LABEL = re.compile("|".join(f"(?P<{k}>{v})" for k, v in FIELDS.items()), re.IGNORECASE)
CLAUSE = re.compile(r"[。？！!?；;\n]|\.(?=\s|$)")
PAIR = re.compile(r"^\s*(?:[-*]\s+)?([\w .\-/]{2,40})\s*[:：=]\s*([^\n]{1,160})$")
TIME = re.compile(r"((?:\d{1,2}:)?\d\d:\d\d[.,]\d{3})\s*-->\s*((?:\d{1,2}:)?\d\d:\d\d[.,]\d{3})")


def project(text):
    values = {normalize(m[1] or m[2]) for m in PROJECT.finditer(text)}
    return next(iter(values)) if len(values) == 1 else ("*" if values else "")


def subject(text):
    values = [key for key, pattern in DELIVERABLE.items() if pattern.search(text)]
    return values[0] if len(values) == 1 else ("*" if values else "")


def properties(text):
    return list(dict.fromkeys(m.lastgroup for m in LABEL.finditer(text)))


def normalized(key, match):
    if key == "video_codec":
        value = re.sub(r"\s+", " ", match[0].lower()).removeprefix("apple ")
        return {"h265": "h.265", "h264": "h.264", "hevc": "h.265", "avc": "h.264"}.get(
            value, value
        ), None
    if key == "resolution":
        return f"{match[1]}×{match[2]}", "px"
    n = Decimal(match[1].replace(",", ""))
    unit = match[2].lower()
    if key == "audio_sample_rate":
        return int(n * (1000 if unit.startswith(("k", "千")) else 1)), "Hz"
    if key == "bit_rate":
        return int(n * {"g": 10**9, "m": 10**6, "k": 1000}.get(unit[0], 1)), "bps"
    return float(n), "fps" if key == "frame_rate" else "bit"


def statements(text):
    # For pipe tables column labels travel with their values, even in later chunks.
    headers = []
    for line in text.splitlines():
        if "|" in line:
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if all(re.fullmatch(r":?-{2,}:?", c) for c in cells):
                continue
            if not headers:
                headers = cells
                continue
            if len(cells) == len(headers):
                yield "，".join(f"{k}：{v}" for k, v in zip(headers, cells, strict=True))
                continue
        headers = []
        for sentence in CLAUSE.split(line):
            if sentence.strip():
                yield sentence.strip()


def extract(text, limit=MAX_FACTS):
    return [fact for fact, _ in islice(witnesses(text), limit)]


def claim(sentence, clause, key, value, unit):
    state = "asserted"
    if UNKNOWN.search(clause):
        state, value = "explicitly_unknown", None
    elif NEGATIVE.search(clause):
        state = "negative"
    elif CONDITIONAL.search(sentence):
        state = "conditional"
    return {
        "property": key,
        "value": value,
        "unit": unit,
        "polarity": state,
        "project": project(clause) or project(sentence),
        "subject": subject(clause) or subject(sentence),
        "quote": sentence[:512],
    }


def witnesses(text):
    """Keep the exact clause for query-time scope checks, out of the stored fact."""
    for sentence in statements(text):
        # Split enumerations to keep a negation or a qualifier next to its own value.
        for clause in re.split(r"，|(?<!\d),|,(?!\d)", sentence):
            clause = clause.strip()
            if not clause:
                continue

            matched = set()
            for key, pattern in VALUES.items():
                for match in pattern.finditer(clause):
                    if key == "audio_sample_rate" and not re.search(
                        r"采样|取样|音频|sample|声道", sentence, re.IGNORECASE
                    ):
                        continue
                    if key == "bit_depth" and key not in properties(clause) and match[2] == "位":
                        continue
                    yield claim(sentence, clause, key, *normalized(key, match)), clause
                    matched.add(key)
            for key in properties(clause):
                if key not in matched and UNKNOWN.search(clause):
                    yield claim(sentence, clause, key, None, None), clause
                    matched.add(key)
            pair = PAIR.fullmatch(clause)
            if pair and not matched:
                yield claim(sentence, clause, normalize(pair[1].strip()), pair[2].strip(), None), clause
