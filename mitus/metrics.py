"""Thước đo dùng chung cho train.py và bench.py."""


def distance(a, b):
    """Khoảng cách sửa Levenshtein."""
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, y in enumerate(b, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (x != y))
    return d[-1]
