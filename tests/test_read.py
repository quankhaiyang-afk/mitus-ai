"""Chất lượng và các tuỳ chọn của MitusOCR.read()."""
import cv2
import numpy as np
import pytest
from conftest import SAMPLES

import bench


def texts(res):
    return [r["text"] for r in res]


def accuracy(res, name):
    gold = [g for g in map(bench.norm, (SAMPLES / f"{name}.txt").read_text("utf-8").splitlines()) if g]
    return 1 - bench.score(texts(res), gold)[0] / sum(map(len, gold))


def shrink(g, k):
    return cv2.resize(g, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)


def test_small_text(ocr, bill):
    from mitus.ocr import to_gray
    para = to_gray(SAMPLES / "02_doan_van.png")
    assert accuracy(ocr.read(shrink(bill, .67)), "01_hoa_don") > .975
    assert accuracy(ocr.read(shrink(para, .5)), "02_doan_van") > .95


def test_crop_far_down_a_long_image(ocr, bill):
    from mitus.ocr import crop
    long = np.full((40000, 640), 255, np.uint8)
    long[39000:39650] = bill
    for (c, size, a), want in zip(ocr.detect(bill), texts(ocr.read(bill))):
        line = crop(long, (c + [0, 39000], size, a))[1]
        assert ocr.recognize([line])[0][0] == want


@pytest.mark.parametrize("n", [1, 960, 961, 1000, 1500, 7801])
def test_tile_starts(n):
    from mitus.ocr import tile_starts
    s = tile_starts(n, 960)
    assert s[0] == 0 and s[-1] + 960 >= n and s[-1] < n
    assert all(v % 4 == 0 for v in s) and all(b - a <= 960 - 100 for a, b in zip(s, s[1:]))


def test_long_screenshot(ocr, bill):
    assert len(ocr.read(np.tile(bill, (5, 1)))) == 5 * 41
    ocr.tile = False
    try:
        assert len(ocr.read(np.tile(bill, (5, 1)))) < 5 * 41
    finally:
        ocr.tile = True


def test_large_sheet_with_small_text(ocr, bill):
    assert len(ocr.read(np.tile(bill, (3, 4)))) == 12 * 41


def test_large_text_is_detected_once(ocr, bill, monkeypatch):
    calls = []
    heat = ocr.heat
    monkeypatch.setattr(ocr, "heat", lambda g, s: calls.append(s) or heat(g, s))
    big = cv2.resize(bill, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
    assert accuracy(ocr.read(big), "01_hoa_don") > .98 and len(calls) == 1


def test_tiny_image_is_zoomed(ocr, bill):
    assert accuracy(ocr.read(shrink(bill, .5)), "01_hoa_don") > .90


def test_blank_image_is_not_zoomed(ocr, monkeypatch):
    calls = []
    heat = ocr.heat
    monkeypatch.setattr(ocr, "heat", lambda g, s: calls.append(s) or heat(g, s))
    assert ocr.read(np.full((300, 300), 255, np.uint8)) == [] and calls == [1]


def test_min_conf(ocr, bill):
    full = ocr.read(bill)
    cut = sorted(r["conf"] for r in full)[10]
    assert ocr.read(bill, min_conf=cut) == [r for r in full if r["conf"] >= cut]


def test_symbols(ocr, bill, monkeypatch):
    monkeypatch.setattr(ocr, "recognize", lambda ims, words: [("***", .9), ("", 0.)] + [("a1", .9)] * (len(ims) - 2))
    assert len(ocr.read(bill)) == 39
    assert texts(ocr.read(bill, symbols=True))[0] == "***" and len(ocr.read(bill, symbols=True)) == 40


def test_region(ocr, bill):
    full = {r["text"]: np.array(r["box"]) for r in ocr.read(bill)}
    part = ocr.read(bill, region=(0, 0, 640, 200))
    assert 3 <= len(part) < 15
    for r in part[:3]:
        assert np.abs(full[r["text"]] - r["box"]).max() < 4
    low = ocr.read(bill, region=(0, 400, 640, 250))[2]
    assert np.abs(full[low["text"]] - low["box"]).max() < 4
    with pytest.raises(ValueError, match="region"):
        ocr.read(bill, region=(700, 0, 10, 10))


def test_row_numbers(ocr, bill):
    rows = {}
    for r in ocr.read(bill):
        rows.setdefault(r["row"], []).append(r["text"])
    assert ["Nước mắm cốt 500ml", "1", "65.000", "65.000"] in rows.values()
    assert list(rows) == sorted(rows)


def test_two_column_page(ocr):
    from mitus.ocr import to_gray
    a, b = (to_gray(SAMPLES / f"{n}.png")[:500] for n in ("02_doan_van", "07_english"))
    page = np.full((500, 1800), 255, np.uint8)
    page[:, :900], page[:, 900:] = a, b
    got = " ".join(texts(ocr.read(page, order="columns")))
    assert got.index("Buổi sáng") < got.index("ngã ba") < got.index("Getting Started") < got.index("grind size")
    with pytest.raises(ValueError, match="order"):
        ocr.read(page, order="cot")


@pytest.mark.parametrize("k", [1, 2, 3])
def test_rotate(ocr, k):
    from mitus.ocr import to_gray
    g = to_gray(SAMPLES / "05_danh_thiep.png")
    want = ocr.read(g)
    got = ocr.read(np.rot90(g, k), rotate=True)
    assert texts(got) == texts(want)
    from mitus.ocr import unturn
    for a, b in zip(got, want):                              # xoay ngược toạ độ phải trùng với ảnh đứng
        assert np.abs(unturn(np.array(a["box"]), k, *g.shape) - b["box"]).max() < .2


def test_rotate_prefers_more_text(ocr, monkeypatch):
    line = lambda text, conf: [{"text": text, "conf": conf, "row": 0, "box": np.zeros((4, 2))}]
    turns = iter([line("x" * 3, .6), line("x" * 27, .8), line("đọc đúng chiều nhưng ảnh mờ", .88), line("I", .95)])
    monkeypatch.setattr(ocr, "_read", lambda *a: next(turns))
    assert texts(ocr.read(np.zeros((9, 9), np.uint8), rotate=True)) == ["đọc đúng chiều nhưng ảnh mờ"]


def test_rotate_costs_nothing_when_upright(ocr, bill, monkeypatch):
    calls = []
    detect = ocr.detect
    monkeypatch.setattr(ocr, "detect", lambda g: calls.append(1) or detect(g))
    ocr.read(bill, rotate=True)
    assert len(calls) == 1


def test_words(ocr, bill):
    res = ocr.read(bill, words=True)
    for r in res:
        assert " ".join(w["text"] for w in r["words"]) == r["text"]
        xs = [(w["box"][0][0], w["box"][1][0]) for w in r["words"]]
        assert xs[0][0] >= r["box"][0][0] - .1 and xs[-1][1] <= r["box"][1][0] + .1
        assert all(a < b for a, b in xs) and all(p[1] <= q[0] + .1 for p, q in zip(xs, xs[1:]))
    line = next(r for r in res if r["text"].startswith("Số 12"))
    w = np.array(line["words"][1]["box"])                    # đọc lại đúng vùng của từ "12"
    x, y = w.min(0).astype(int)
    assert "12" in " ".join(texts(ocr.read(bill, region=(x, y, *(np.ptp(w, 0).astype(int) + 1)))))


def test_read_text(ocr, bill):
    lines = ocr.read_text(bill).split("\n")
    assert "Nước mắm cốt 500ml\t1\t65.000\t65.000" in lines
    assert ocr.read_text(np.full((99, 99), 255, np.uint8)) == ""


def test_read_lines(ocr, bill):
    res = ocr.read(bill)
    cuts = []
    for r in res:
        (x0, y0), (x1, y1) = np.floor(np.min(r["box"], 0)).astype(int), np.ceil(np.max(r["box"], 0)).astype(int)
        cuts.append(np.dstack([bill[y0:y1, x0:x1]] * 3))
    got = [t for t, _ in ocr.read_lines(cuts)]
    assert sum(a == b for a, b in zip(got, texts(res))) >= len(res) - 2
    assert ocr.read_lines([]) == []


def test_timing(ocr, bill):
    ocr.read(bill)
    t = ocr.timing
    assert set(t) == {"load", "det", "crop", "rec", "total"} and all(v > 0 for v in t.values())
    assert sum(v for k, v in t.items() if k != "total") <= t["total"] * 1.001
