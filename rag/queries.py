"""Deterministic query planning shared by search and the evidence API."""

import re
import unicodedata
from dataclasses import dataclass

from . import native

# ASCII boundaries keep 版本7.2.5 usable without matching 7.2.5 inside 7.2.50.
IDENTIFIER = re.compile(
    r"(?<![a-z0-9_.])(?:[a-z0-9]+(?:(?:[._-]|->)[a-z0-9]+)+|[a-z]+[0-9][a-z0-9]*)"
    r"(?![a-z0-9_]|[.-][a-z0-9])"
)
# Keep decimal measurements searchable, but do not require the very value
# being checked as a release identifier on every candidate source.
MEASUREMENT = re.compile(
    r"(?<![a-z0-9_.])\d+\.\d+\s*(?:fps|k?hz|[gmk]?bps|[gmk]bit/s|bits?|帧/秒|帧每秒|千?赫兹?)"
    r"(?![a-z0-9_])"
)
HAN = re.compile(r"[\u3400-\u9fff]+")
WORDS = re.compile(r"[\u3400-\u9fff]|[^\W_\u3400-\u9fff]+")
COMMON = """
the and for with that this from are was were does did how many what which when where who why vs versus compare difference
is it in on of to an as at be by do or if can has have not between into about
什么 哪些 哪个 怎么 怎样 如何 为什 是什 么是 多少 用的 的是 了哪 可以 是否
"""
COMMON = set(COMMON.split())
FILLER = re.compile(
    r"请问|请告诉我|请介绍|请解释|为什么|是什么|什么是|有什么|如何|怎样|怎么|哪些|哪个|什么|"
    r"多少|是否|可以|能否|有关|区别|差异|不同|对比|比较|分别|以及|的|了|吗"
)
DEFAULT_ALIASES = {
    "h.265": ["h265", "hevc"],
    "h.264": ["h264", "avc"],
    "s-log3": ["slog3", "s log 3"],
    "色彩管理": ["color management", "colour management"],
    "查找表": ["lut", "lookup table"],
    "达芬奇": ["davinci resolve"],
}
COMPARE = re.compile(
    r"对比|比较|区别|差异|有何不同|\b(?:versus|vs|compare|difference)\b", re.IGNORECASE
)
SEPARATOR = re.compile(
    r"\s*(?:\b(?:versus|and|with)\b|\bvs\b\.?|以及|与|(?<!饱)和|、|跟|相比)\s*", re.IGNORECASE
)
CLAUSES = re.compile(
    r"[？?；;]|[，,]\s*(?:并且|同时|还要|再|然后|以及|还)|并且|同时|以及|\band then\b", re.IGNORECASE
)


def normalize(text):
    return unicodedata.normalize("NFKC", text).casefold()


def identifiers(text):
    return normalized_identifiers(normalize(text))


def normalized_identifiers(text):
    if native.core:
        return native.core.identifiers(text)
    return set(IDENTIFIER.findall(text))


def terms(text):
    # FTS5 would otherwise treat a continuous Chinese sentence as one term.
    text = normalize(text)
    if native.core:
        return native.core.terms(text)
    words = WORDS.findall(text)
    return words + sorted(set(IDENTIFIER.findall(text)).difference(words))


def units(text):
    """Use ordered Han pairs for coverage and novelty, not isolated common characters."""
    return normalized_units(normalize(text))


def normalized_units(text, wanted=None):
    """Optionally keep just the query concepts, without normalizing a candidate again."""
    if native.core:
        if wanted is None:
            return native.core.units(text, COMMON)
        return native.core.units(text, COMMON, wanted)
    result = {w for w in WORDS.findall(text) if not HAN.fullmatch(w) and w not in COMMON}
    for run in HAN.findall(text):
        result.update(run[i : i + 2] for i in range(len(run) - 1) if run[i : i + 2] not in COMMON)
    return result if wanted is None else result & wanted


def clean(text):
    return " ".join(FILLER.sub(" ", normalize(text)).strip(" ?？,，。!！").split())


def term_pattern(name):
    """Preserve identifier boundaries for alias substitutions and source spans."""
    literal = re.escape(name)
    if HAN.search(name):
        return literal
    if IDENTIFIER.fullmatch(name.casefold()):
        return rf"(?<![a-z0-9_.]){literal}(?![a-z0-9_]|[.-][a-z0-9])"
    return rf"(?<![a-z0-9_]){literal}(?![a-z0-9_])"


def contains(text, name, found=None):
    if not name or name not in text:
        return False
    if HAN.search(name):
        return True
    if IDENTIFIER.fullmatch(name):
        return name in (found if found is not None else normalized_identifiers(text))
    return bool(re.search(r"(?<![a-z0-9_])" + re.escape(name) + r"(?![a-z0-9_])", text))


@dataclass(frozen=True)
class Requirement:
    """A query or subquestion needs its named entities and supporting details together."""

    text: str
    names: frozenset[str]
    details: frozenset[str]

    def covered(self, text, terms, matches):
        if not self.names and not self.details:
            return bool(self.text and self.text in text)
        return self.names <= matches and len(self.details & terms) * 2 >= len(self.details)


@dataclass(frozen=True)
class Plan:
    query: str
    intent: str
    parts: tuple[str, ...]
    variants: tuple[str, ...]
    aliases: tuple[tuple[str, ...], ...]
    literals: frozenset[str]
    phrases: tuple[str, ...]
    concepts: frozenset[str]

    def matches(self, text, found=None):
        """Return the literal groups in normalized text, treating aliases as alternatives."""
        if not self.literals and not self.aliases:
            return set()
        if found is None:
            found = normalized_identifiers(text)
        result = set(self.literals.intersection(found))
        for group in self.aliases:
            if any(contains(text, name, found) for name in group):
                result.add(group[0])
        return result

    def requirement(self, part=None):
        text = clean(self.query) if part is None else part
        names = (
            self.literals | {group[0] for group in self.aliases}
            if part is None
            else frozenset(self.matches(part))
        )
        # Strip longer identifiers first. Alias spellings are alternatives,
        # so matching HEVC must not additionally require the tokens H and 265.
        variants = self.literals | {name for group in self.aliases for name in group}
        details = text
        for name in sorted(variants, key=lambda value: (-len(value), value)):
            if name in details:
                details = re.sub(term_pattern(name), " ", details)
        details = re.sub("版本|型号|手册|文档|分别|查询|请问", " ", details)
        return Requirement(text, names, frozenset(normalized_units(details)))


def plan_query(query, options):
    # The legacy endpoint accepts much longer inputs. Bound optional expansions
    # independently of the original query, which still reaches both retrievers.
    text = normalize(query[:1024]).strip()
    found = normalized_identifiers(MEASUREMENT.sub(" ", text))
    if COMPARE.search(text):
        intent = "compare"
        subject = re.sub(r"^(?:what is the )?(?:the )?difference between\s+", "", text)
        pieces = [COMPARE.sub(" ", p) for p in SEPARATOR.split(subject, maxsplit=3)]
    else:
        pieces = CLAUSES.split(text, maxsplit=3)
        # Parallel fields often share one question mark ("视频编码和音频采样率").
        # Require a meaningful term on both sides to avoid splitting single words.
        if not any(part.strip() for part in pieces[1:]):
            fields = re.split(r"(?<!饱)和|与|、|\band\b", text, maxsplit=3)
            if len(fields) > 1 and all(normalized_units(clean(part)) for part in fields):
                pieces = [field.replace("分别", "") for field in fields]
        if re.search(r"故障|报错|错误|失败|无法|异常|\b(?:error|fail\w*|troubleshoot)\b", text):
            intent = "troubleshoot"
        elif re.search(r"如何|怎么|步骤|设置|配置|启用|\b(?:how|steps|configure)\b", text):
            intent = "procedure"
        elif re.search(r"手册|文档|章节|目录|文件名|\b(?:chapter|manual)\b", text):
            intent = "navigate"
        elif found or re.search(r"参数|多少|型号|版本|帧率|规格", text):
            intent = "fact"
        else:
            intent = "concept"
    parts = tuple(dict.fromkeys(p for item in pieces if (p := clean(item))))
    if len(parts) < 2:
        parts = ()
    variants = list(parts)
    groups = []
    literals = found.copy()
    for key, values in (DEFAULT_ALIASES | options.aliases).items():
        group = tuple(dict.fromkeys(normalize(v).strip() for v in (key, *values)))
        matched = next((name for name in group if contains(text, name, found)), None)
        if not matched:
            continue
        groups.append(group)
        literals.difference_update(group)
        pattern = re.compile(term_pattern(matched))
        for name in group:
            if name != matched:
                variants.append(pattern.sub(lambda _, replacement=name: replacement, text))
        if len(groups) == 6:
            break
    phrases = []
    cleaned = clean(text)
    for run in HAN.findall(cleaned):
        if 2 <= len(run) <= 32:
            phrases.append(run)
    variants = [v for v in dict.fromkeys(variants) if v and v != text and len(v) <= 1024]
    return Plan(
        query,
        intent,
        parts,
        tuple(variants[: options.max_expansions]),
        tuple(groups),
        frozenset(literals),
        tuple(dict.fromkeys(phrases))[:12],
        frozenset(normalized_units(cleaned)),
    )
