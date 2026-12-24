"""Xếp các dòng đã dò theo thứ tự đọc. Mỗi dòng là (tâm, (rộng, cao), góc độ)."""
import math

import numpy as np


def group_rows(boxes, page=None):
    """Gom các ô chữ cùng độ cao thành hàng, hàng từ trên xuống, trong hàng từ trái sang. page: góc nghiêng của trang."""
    if page is None:
        page = float(np.median([b[2] for b in boxes])) if boxes else 0.
    t = math.radians(page)
    y = lambda b: b[0][1] * math.cos(t) - b[0][0] * math.sin(t)
    rows = []
    for b in sorted(boxes, key=y):
        if rows and y(b) - y(rows[-1][-1]) < .4 * min(b[1][1], rows[-1][-1][1][1]):
            rows[-1].append(b)
        else:
            rows.append([b])
    return [sorted(r, key=lambda b: b[0][0]) for r in rows]


def group_columns(boxes, page=None):
    """Như group_rows, nhưng khối có nhiều cột thì đọc hết cột trái rồi mới sang cột phải."""
    if page is None:
        page = float(np.median([b[2] for b in boxes])) if boxes else 0.
    t = math.radians(page)
    x = lambda b: b[0][0] * math.cos(t) + b[0][1] * math.sin(t)
    rows, out, i = group_rows(boxes, page), [], 0
    while i < len(rows):
        best = None
        for j in range(i + 1, len(rows) + 1):                # khối rows[i:j] lớn nhất còn một khe trắng chạy suốt
            block = sorted((b for r in rows[i:j] for b in r), key=lambda b: x(b) - b[1][0] / 2)
            need, end, gap = np.median([b[1][1] for b in block]), None, None
            for k, b in enumerate(block):
                lo = x(b) - b[1][0] / 2
                if end is not None and lo - end >= need and (gap is None or lo - end > gap[0]):
                    gap = lo - end, k
                end = max(end or lo, x(b) + b[1][0] / 2)
            if gap is None:
                break
            left, right = block[:gap[1]], block[gap[1]:]
            if min(len(group_rows(left, page)), len(group_rows(right, page))) >= 3:
                best = j, left, right
        if best:
            i = best[0]
            out += group_columns(best[1], page) + group_columns(best[2], page)
        else:
            out.append(rows[i])
            i += 1
    return out
