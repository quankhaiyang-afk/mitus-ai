import numpy as np

from mitus.layout import group_columns, group_rows


def box(x, y, w=100, h=20, a=0.):
    """Ô chữ có góc trên trái (x, y)."""
    return np.array([x + w / 2, y + h / 2]), (w, h), a


def corner(b):
    return round(b[0][0] - b[1][0] / 2), round(b[0][1] - b[1][1] / 2)


def test_rows():
    rows = group_rows([box(300, 52), box(0, 0), box(0, 50), box(150, 1)])
    assert [[corner(b) for b in r] for r in rows] == [[(0, 0), (150, 1)], [(0, 50), (300, 52)]]
    assert group_rows([]) == []


def test_tilted_page():
    t = np.radians(5)
    turn = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    boxes = [(turn @ c, s, 5.) for c, s, _ in (box(x, y) for y in (0, 40, 80) for x in (0, 400))]
    assert [len(r) for r in group_rows(boxes)] == [2, 2, 2]


def test_columns():
    title, foot = box(0, 0, 500), box(0, 300, 500)
    left, right = [box(0, y, 200) for y in range(40, 280, 40)], [box(260, y, 200) for y in range(40, 280, 40)]
    got = [corner(b) for r in group_columns(right + [foot] + left + [title]) for b in r]
    assert got == [corner(b) for b in [title, *left, *right, foot]]
    assert group_columns([]) == []


def test_columns_keeps_plain_text():
    para = [box(0, y, 500 - y) for y in range(0, 200, 40)]
    assert [len(r) for r in group_columns(para)] == [1] * 5
