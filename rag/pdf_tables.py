"""Table geometry shared by the PDF reader and the token-aware row splitter."""

import itertools
import re
from collections import defaultdict
from dataclasses import dataclass

from .blocks import block, table


@dataclass
class Line:
    box: tuple
    text: str
    size: float
    flags: int
    group: int
    bullet: bool = False

    @property
    def x(self):
        return self.box[0]

    @property
    def y(self):
        return (self.box[1] + self.box[3]) / 2


def cell(lines):
    """Vector bullets are drawings in many office exports, not text glyphs."""
    if not lines:
        return ""
    indents = sorted({round(line.x / 6) for line in lines if line.bullet})
    parts = []
    item = last = None
    for line in sorted(lines, key=lambda line: (line.group, line.y, line.x)):
        if line.bullet:
            depth = indents.index(round(line.x / 6))
            parts.append(("\n" if parts else "") + "　" * depth + "• " + line.text)
            item = line
        elif item and line.x < item.x - 6 or last and line.y - last.y > line.size * 2.2:
            # Text back at the cell margin, or after a gap, is not part of the bullet.
            parts.append("\n" + line.text)
            item = None
        elif parts:
            parts.append(" " + line.text)
        else:
            parts.append(line.text)
        last = line
    return "".join(parts)


def horizontal_groups(lines, drawings, width):
    # Unruled columns often have only horizontal separators. A gap between
    # two tables contains prose rather than a pair of aligned key/value starts.
    edges = defaultdict(list)
    for rect in drawings:
        if rect.height < 1.5 and rect.width > 20:
            edges[round(rect.y0)].append(rect)
    groups = defaultdict(list)
    for y, parts in edges.items():
        left = min(r.x0 for r in parts)
        right = max(r.x1 for r in parts)
        if right - left > width * 0.28:
            groups[round(left), round(right)].append(y)
    for (left, right), ys in groups.items():
        if len(ys) < 3:
            continue
        rules = sorted(ys)
        cells = []
        for top, bottom in itertools.pairwise(rules):
            inside = [l for l in lines if left - 1 <= l.x < right and top <= l.y < bottom]
            starts = sorted([l for l in inside if l.y < top + 18], key=lambda l: l.x)
            if len(starts) < 2 or starts[0].x > left + 14 or starts[-1].x - starts[0].x < 30:
                cells.append(None)
                continue
            split = next((l.x for l in starts if l.x > left + 30), None)
            if split is None or any(l.box[2] > split + 3 for l in inside if l.x < split - 2):
                cells.append(None)
                continue
            cells.append((split, inside))
        start = 0
        while start < len(cells):
            if not cells[start]:
                start += 1
                continue
            split = cells[start][0]
            end = start + 1
            while end < len(cells) and cells[end] and abs(split - cells[end][0]) < 4:
                end += 1
            if end - start >= 2:
                selected = []
                rows = []
                for _, group in cells[start:end]:
                    selected.extend(group)
                    rows.append(
                        [
                            cell([l for l in group if l.x < split - 2]),
                            cell([l for l in group if l.x >= split - 2]),
                        ]
                    )
                above = [
                    l for l in lines if left <= l.x < right and rules[start] - 16 < l.y < rules[start]
                ]
                if len(above) == 2 and abs(above[1].x - split) < 4 and above[0].box[2] < split:
                    rows.insert(0, [l.text for l in above])
                    selected.extend(above)
                else:
                    rows.insert(0, ["项目", "值"])
                yield (left, rules[start], right, rules[end]), rows, selected
            start = end


def grid_rows(lines, grid):
    # Use text spans, not extract() strings: the latter drops superscript flags,
    # joins bullets and leaves vertical merges as undifferentiated None values.
    rows = []
    used = []
    spans = {}
    for i, row in enumerate(grid.rows):
        values = []
        for j, box in enumerate(row.cells):
            if box is None:
                end, text = spans.get(j, (0, ""))
                values.append(text if end > row.bbox[1] + 1 else "")
                continue
            left, top, right, bottom = box
            group = [
                line
                for line in lines
                if left <= (line.x + line.box[2]) / 2 < right and top <= line.y < bottom
            ]
            used.extend(group)
            text = cell(group)
            values.append(text)
            spans[j] = (bottom, text)
        if any(values):
            rows.append(values)
    return rows, used


def continuation(lines, drawings, previous):
    """Find an open row whose top edge is on the preceding page."""
    if not previous:
        return []
    boundaries = previous["columns"]
    vertical = [r for r in drawings if r.width < 2 and r.y0 < 0 < r.y1]
    if not all(any(abs(r.x0 - x) < 3 for r in vertical) for x in boundaries):
        return []
    bottom = min(r.y1 for r in vertical if any(abs(r.x0 - x) < 3 for x in boundaries))
    bottom = min(
        (
            r.y0
            for r in drawings
            if r.height < 2
            and r.width > 25
            and boundaries[0] - 2 <= r.x0 < boundaries[-1]
            and 0 < r.y0 < bottom
        ),
        default=bottom,
    )
    parts = [l for l in lines if boundaries[0] <= l.x < boundaries[-1] and l.y < bottom]
    if not parts or any(l.x < boundaries[1] for l in parts):
        return []
    for j, (left, right) in enumerate(itertools.pairwise(boundaries)):
        value = cell([line for line in parts if left <= line.x < right])
        if value:
            old = previous["rows"][-1][j]
            if old and value.startswith("•") and "　•" in old:
                value = "　" + value
            previous["rows"][-1][j] = old + ("\n" if value.lstrip().startswith("•") else " ") + value
    return parts


def tables(page, lines, drawings, previous):
    entries = []
    n = page.number + 1
    carry = continuation(lines, drawings, previous)
    taken = {id(l) for l in carry}
    last = None
    # Avoid invoking table recognition for illustrations with no ruled structure.
    if sum(r.height < 2 and r.width > 40 for r in drawings) < 2 and not carry:
        return entries, taken, last, carry
    vertical = any(r.width < 2 and r.height > 20 for r in drawings)
    if not vertical:
        for box, rows, used in horizontal_groups(lines, drawings, page.rect.width):
            taken.update(id(l) for l in used)
            entries.append(
                (
                    box,
                    block("", "table", n)
                    | {"rows": rows, "columns": [], "row_pages": [n] * len(rows), "caption": ""},
                )
            )
        return entries, taken, last, carry
    for grid in page.find_tables(strategy="lines_strict").tables:
        if grid.col_count < 2:
            continue
        box = grid.bbox
        available = [l for l in lines if id(l) not in taken]
        rows, used = grid_rows(available, grid)
        if not rows or not used:
            continue
        cols = [c[0] for c in grid.rows[0].cells if c] + [box[2]]
        taken.update(id(l) for l in used)
        adjacent = (
            previous
            and box[1] < page.rect.height * 0.22
            and len(cols) == len(previous["columns"])
            and all(abs(a - b) < 4 for a, b in zip(cols, previous["columns"]))
        )
        if adjacent and (carry or rows[0] == previous["rows"][0] or not rows[0][0]):
            if rows[0] == previous["rows"][0]:
                rows.pop(0)
            if rows and not rows[0][0]:
                tail = previous["rows"][-1]
                for j, text in enumerate(rows.pop(0)):
                    if text:
                        tail[j] += " " + text
            previous["rows"].extend(rows)
            previous["row_pages"].extend([n] * len(rows))
            last = previous
        else:
            captions = [
                l
                for l in available
                if id(l) not in taken
                and 0 < box[1] - l.y < 24
                and re.match(r"^(?:Table\s*\d|表\s*\d)", l.text, re.IGNORECASE)
            ]
            taken.update(id(l) for l in captions)
            last = block("", "table", n) | {
                "rows": rows,
                "columns": cols,
                "row_pages": [n] * len(rows),
                "caption": " ".join(l.text for l in captions),
            }
            entries.append((box, last))
        if box[3] < page.rect.height * 0.86:
            last = None
        previous = None
    return entries, taken, last, carry


def finish_table(item):
    rows = item.pop("rows")
    item.pop("columns")
    item["markdown"] = table(rows)
    if item["caption"]:
        item["markdown"] = item["caption"] + "\n\n" + item["markdown"]
