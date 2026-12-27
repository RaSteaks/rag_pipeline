"""Literal evidence for graph edges and short, contrasting names for regions."""

import re
from collections import Counter

from .entities import ACRONYM, vocabulary
from .queries import COMMON, DEFAULT_ALIASES, HAN, IDENTIFIER, normalize

# Keep the original spelling as the key. Aliases share a frequency and a vote,
# but an alias never provides evidence for a spelling absent at either endpoint.
TECHNICAL = 4
TITLE = 2
HEADING = 1
BOILERPLATE = """
    chapter part section page book volume vol appendix annex references bibliography introduction
    abstract preface overview summary contents index conclusion conclusions acknowledgements
    acknowledgments author authors edition version draft copyright figure table text pdf html www
    http https org com doi et al using based study analysis results methods research report
    standard recommendation technical document documents notes guide manual file example examples
    new model models approach more via also etc all other first second third general basic
    前言 引言 简介 序言 摘要 概述 介绍 导言 导论 绪论 说明 作者 编者 目录 正文 开头 参考 参考文献
    附录 附件 索引 文献 鸣谢 致谢 总结 结论 章节 其他 相关 文档 标准 建议书 方法 研究 分析 应用
    报告 版本 示例 案例 说明书 指南 手册 内容 技术 基础 原理 文件 论文 测试 实验 结果 模型
"""
STOP = COMMON | set(BOILERPLATE.split())
# Match the whole designator before looking for individual acronyms or words.
# IDENTIFIER is normally run on normalized query text. Here the match itself is displayed.
DESIGNATOR = re.compile(
    r"(?<![a-z0-9_.])(?:st|iso|iec|cie|smpte|rfc|din|ieee|en|gb|bt\.?) +\d+(?:[.-]\d+)*"
    r"(?![a-z0-9_])|(?:" + IDENTIFIER.pattern + r")\+?",
    re.IGNORECASE | re.ASCII,
)
WORD = re.compile(r"(?<![a-zA-Z0-9_])[a-zA-Z]{2,}(?![a-zA-Z0-9_])")
BYLINE = re.compile(
    r"(?:作者|编著|译者|主编|撰写|\b(?:by|authors?|edited|translated)\b)[^|；;\n]*"
    r"|(?:[a-z.-]+ +){1,4}et al\b\.?|[\u3400-\u9fff]{2,4}\s*(?:著|编著|主编|译)(?=$|[\s，。])",
    re.IGNORECASE,
)
NUMBERING = re.compile(r"第\s*[零〇一二三四五六七八九十百千\d]+\s*[章节篇卷部页]|附录\s*[A-Z\d]?")
BREAK = re.compile(
    r"以及|关于|基于|采用|使用|支持|包括|包含|介绍|研究|分析|与|和|的|及|是|为|在|了|对比于"
)
# Body text is less selective than headings. Keep compact noun phrases, never
# arbitrary substrings cut from long Han runs.
NOUN = re.compile(
    r"(?:度|率|值|函数|模型|空间|转换|变换|校正|编码|曲线|管理|映射|矩阵|算法|量化|适应|色域)$"
)
SUFFIX = re.compile(r"函数|模型|参数|方法|算法|矩阵|变换|曲线|步长")


class Vocabulary:
    def __init__(self, aliases):
        self.aliases = aliases
        self.dictionary = re.compile(vocabulary(aliases).pattern, re.IGNORECASE | re.ASCII)
        self.keys = {
            normalize(term): normalize(name)
            for name, variants in (DEFAULT_ALIASES | aliases).items()
            for term in (name, *variants)
        }

    def key(self, term):
        word = normalize(term)
        return self.keys.get(word, word)

    def collect(self, terms, text, source=0):
        if not text:
            return
        if source:
            text = NUMBERING.sub("|", BYLINE.sub("|", text))

        # Mask whole matches before the next pass, so BT.2100 cannot also
        # contribute BT, or a two-word dictionary entry two separate labels.
        def technical(match):
            word = match[0]
            if 2 <= len(word) <= 16 and normalize(word) not in STOP and not word[0].isdigit():
                terms[word] = max(terms.get(word, 0), TECHNICAL + source)
            return "|"

        text = self.dictionary.sub(technical, text)
        text = DESIGNATOR.sub(technical, text)
        text = ACRONYM.sub(technical, text)
        for run in HAN.findall(text):
            for word in BREAK.split(run):
                if 2 <= len(word) <= 12 and word not in STOP and (source or NOUN.search(word)):
                    terms[word] = max(terms.get(word, 0), source)
                    # Contrast sensitivity is also named in "对比敏感度函数".
                    # Only strip a complete suffix after another noun ending.
                    stem = word[:-2]
                    if len(stem) >= 2 and SUFFIX.fullmatch(word[-2:]) and NOUN.search(stem):
                        terms[stem] = max(terms.get(stem, 0), min(HEADING, source))
        if not source:
            return
        previous = None
        for match in WORD.finditer(text):
            word = match[0]
            if len(word) > 16 or normalize(word) in STOP:
                previous = None
                continue
            if previous and text[previous.end() : match.start()] == " ":
                phrase = text[previous.start() : match.end()]
                if len(phrase) <= 16:
                    terms[phrase] = max(terms.get(phrase, 0), source)
            terms[word] = max(terms.get(word, 0), source)
            previous = match


def read_terms(db, version, documents, vocabulary):
    """Bound both indexed lookups per revision. Tokenize after releasing the catalogue lock."""
    values = ",".join(["(?,?)"] * len(documents))
    rows = db.rows(
        f"""WITH wanted(doc_id,revision) AS (VALUES {values})
            SELECT d.doc_id,d.title,
            (SELECT group_concat(title,char(10)) FROM (
              SELECT title FROM sections WHERE doc_id=d.doc_id AND NOT synthetic
              ORDER BY position LIMIT 32)) headings,
            (SELECT group_concat(sample,char(0)) FROM (
              SELECT substr(body,1,513) sample FROM chunks WHERE doc_id=d.doc_id
              AND version=? AND revision=d.revision ORDER BY position LIMIT 6)) body
            FROM wanted w JOIN documents d ON d.doc_id=w.doc_id AND d.revision=w.revision""",
        [*(v for pair in documents for v in pair), version],
    )
    result = {}
    for row in rows:
        terms = {}
        vocabulary.collect(terms, row["title"], TITLE)
        vocabulary.collect(terms, row["headings"], HEADING)
        # Do not turn a word crossing the sample boundary into a new term.
        samples = (row["body"] or "").split("\0")
        vocabulary.collect(
            terms, "\n".join(re.sub(r"[\w.+-]+$", "", s) if len(s) == 513 else s for s in samples)
        )
        result[row["doc_id"]] = (row["title"], terms)
    return result


def explain(pairs, terms, vocabulary):
    count = Counter()
    for words in terms.values():
        count.update({vocabulary.key(w) for w in words})
    links = []
    for a, b, score in pairs:
        left, right = terms[a], terms[b]
        candidates = []
        for word in left.keys() & right.keys():
            key = vocabulary.key(word)
            if count[key] > max(2, len(terms) * 0.5):
                continue
            source = min(left[word], right[word])
            candidates.append((source < TECHNICAL, count[key], -source, -len(word), word))
        selected = {}
        for *_, word in sorted(candidates):
            if any(word in w or w in word for w in selected.values()):
                continue
            selected.setdefault(vocabulary.key(word), word)
            if len(selected) == 3:
                break
        links.append([a, b, score, list(selected.values())])
    return links


def names(groups, ids, terms, vocabulary, folder):
    """One vote per node, weighted by title/outline support and local specificity."""
    frequency = Counter()
    votes = {}
    folder = normalize(folder)
    for i in ids:
        choices = {}
        for word, source in terms[i].items():
            key = vocabulary.key(word)
            if key == folder or len(word) > 16 or (HAN.search(word) and len(word) > 12):
                continue
            # Prefer the actual title spelling over an alias seen only in prose.
            rank = (source % TECHNICAL, source >= TECHNICAL, len(word), word)
            if key not in choices or choices[key] < rank:
                choices[key] = rank
        votes[i] = choices
        frequency.update(choices.keys())
    used = set()
    for group in groups:
        counts = Counter()
        weights = Counter()
        labels = {}
        for i in group:
            for key, rank in votes[i].items():
                counts[key] += 1
                source = rank[0]
                weights[key] += (1, 3, 4)[source]
                if key not in labels or labels[key] < rank:
                    labels[key] = rank
        candidates = []
        for key, n in counts.items():
            # A singleton is often a filename, a paper's author or a one-off model number.
            outside = (frequency[key] - n) / max(1, len(ids) - len(group))
            contrast = n / len(group) - outside
            if n < 2 or contrast <= 0 or key in used:
                continue
            _, technical, _, word = labels[key]
            phrase = bool(HAN.search(word) or " " in word)
            score = weights[key] * contrast
            # Single capitalized words alongside a subject are often surnames.
            if not technical and not phrase and word.istitle():
                score *= 0.35
            candidates.append((-score, not phrase, not technical, -len(word), word, key))
        if not candidates:
            continue
        *_, word, key = min(candidates)
        used.add(key)
        # A pair of standards can describe complementary halves of one region.
        # Avoid padding an already representative label with a redundant term.
        if labels[key][1] and counts[key] * 4 < len(group) * 3:
            for *_, other, second in sorted(candidates):
                if (
                    not labels[second][1]
                    or word in other
                    or other in word
                    or len(word) + len(other) > 11
                ):
                    continue
                extra = sum(second in votes[i] and key not in votes[i] for i in group)
                if extra >= max(2, len(group) / 3):
                    word = f"{word} 与 {other}"
                    used.add(second)
                    break
        yield word, group
